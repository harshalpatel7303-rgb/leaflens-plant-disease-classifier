"""Milestone 4 evidence: CPU re-evaluation, a colour-histogram baseline and calibration.

Usage (the dataset is not committed; point --data at the extracted Kaggle archive):
    python scripts/m4_evaluation.py --data "/path/to/archive" --out evidence/milestone4_results.json

--data must contain Train/Train, Validation/Validation and Test/Test, each with
Healthy, Powdery and Rust folders (the layout of the Kaggle download).
Requires scikit-learn and matplotlib in addition to requirements.txt.
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import CONFIG, LABELS, MODEL, TRANSFORM  # noqa: E402

SEED = 42
EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def list_split(root):
    items = []
    for index, label in enumerate(LABELS):
        for path in sorted((root / label).iterdir()):
            if path.suffix.lower() in EXTS:
                items.append((path, index))
    return items


def model_probs(items, batch=16):
    probs = []
    with torch.inference_mode():
        for start in range(0, len(items), batch):
            chunk = items[start:start + batch]
            tensors = []
            for path, _ in chunk:
                with Image.open(path) as image:
                    tensors.append(TRANSFORM(image.convert('RGB')))
            probs.append(MODEL(torch.stack(tensors)).softmax(dim=1))
    return torch.cat(probs).numpy()


def metrics(y_true, y_pred, n=3):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for k in range(n):
        tp = cm[k, k]
        precision = tp / cm[:, k].sum() if cm[:, k].sum() else 0.0
        recall = tp / cm[k, :].sum() if cm[k, :].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[LABELS[k]] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': int(cm[k, :].sum())}
    return {
        'accuracy': float(np.trace(cm) / cm.sum()),
        'macro_precision': float(np.mean([v['precision'] for v in per_class.values()])),
        'macro_recall': float(np.mean([v['recall'] for v in per_class.values()])),
        'macro_f1': float(np.mean([v['f1'] for v in per_class.values()])),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }


def ece(probs, y_true, bins=10):
    confidence = probs.max(1)
    correct = probs.argmax(1) == y_true
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            gap = abs(correct[mask].mean() - confidence[mask].mean())
            total += mask.mean() * gap
            rows.append({'bin': [round(lo, 2), round(hi, 2)], 'count': int(mask.sum()),
                         'accuracy': float(correct[mask].mean()), 'confidence': float(confidence[mask].mean())})
    return float(total), rows


def histogram_features(items, bins=16):
    feats = []
    for path, _ in items:
        with Image.open(path) as image:
            hsv = np.asarray(image.convert('RGB').resize((224, 224)).convert('HSV'))
        feat = np.concatenate([np.histogram(hsv[..., c], bins=bins, range=(0, 256))[0] for c in range(3)])
        feats.append(feat / feat.sum())
    return np.array(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='evidence/milestone4_results.json')
    parser.add_argument('--figures', default=None, help='optional folder for the confusion matrix and reliability plots')
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    root = Path(args.data)
    splits = {name: list_split(root / name / name) for name in ('Train', 'Validation', 'Test')}
    results = {'conditions': {
        'device': 'cpu', 'torch': torch.__version__, 'python': platform.python_version(),
        'machine': platform.machine(), 'seed': SEED, 'image_size': CONFIG['image_size'],
        'counts': {name: {LABELS[k]: sum(1 for _, y in items if y == k) for k in range(3)} for name, items in splits.items()},
    }}

    # 1. Fine-tuned MobileNetV2 (the exported weights the app uses)
    for name in ('Validation', 'Test'):
        items = splits[name]
        y = np.array([label for _, label in items])
        start = time.perf_counter()
        probs = model_probs(items)
        seconds = time.perf_counter() - start
        pred = probs.argmax(1)
        block = metrics(y, pred)
        block['ece_10_bins'], block['reliability'] = ece(probs, y)
        block['top2_accuracy'] = float(np.mean([y[i] in np.argsort(probs[i])[-2:] for i in range(len(y))]))
        block['mean_confidence_correct'] = float(probs.max(1)[pred == y].mean())
        block['mean_confidence_wrong'] = float(probs.max(1)[pred != y].mean()) if (pred != y).any() else None
        block['seconds_total'] = seconds
        block['errors'] = [{'file': items[i][0].name, 'true': LABELS[y[i]], 'pred': LABELS[pred[i]],
                            'probs': {LABELS[k]: round(float(probs[i, k]), 4) for k in range(3)}}
                           for i in np.where(pred != y)[0]]
        results[f'mobilenetv2_{name.lower()}'] = block
        if name == 'Test':
            test_probs, test_y = probs, y

    # 2. Majority-class baseline (the training majority is Healthy)
    majority = int(np.argmax([results['conditions']['counts']['Train'][label] for label in LABELS]))
    results['majority_baseline'] = {
        'class': LABELS[majority],
        'validation_accuracy': float(np.mean([y == majority for _, y in splits['Validation']])),
        'test_accuracy': float(np.mean([y == majority for _, y in splits['Test']])),
    }

    # 3. Colour-histogram + logistic regression baseline (proposed in Milestone 1)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x_train = histogram_features(splits['Train'])
    y_train = np.array([y for _, y in splits['Train']])
    scaler = StandardScaler().fit(x_train)  # fitted on the training split only
    clf = LogisticRegression(max_iter=5000, C=1.0, random_state=SEED).fit(scaler.transform(x_train), y_train)
    results['histogram_lr_baseline'] = {'features': 'HSV histogram, 16 bins per channel, 224x224'}
    for name in ('Validation', 'Test'):
        x = scaler.transform(histogram_features(splits[name]))
        y = np.array([label for _, label in splits[name]])
        results['histogram_lr_baseline'][name.lower()] = metrics(y, clf.predict(x))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: (v.get('accuracy') if isinstance(v, dict) and 'accuracy' in v else '...') for k, v in results.items()}, indent=2))

    if args.figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig_dir = Path(args.figures)
        fig_dir.mkdir(parents=True, exist_ok=True)
        cm = np.array(results['mobilenetv2_test']['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=200)
        ax.imshow(cm, cmap='Greens')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > 25 else 'black', fontsize=10)
        ax.set_xticks(range(3), LABELS, fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_xlabel('Predicted class', fontsize=8)
        ax.set_ylabel('True class', fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / 'confusion_test.png')
        plt.close(fig)

        rows = results['mobilenetv2_test']['reliability']
        fig, ax = plt.subplots(figsize=(3.4, 2.8), dpi=200)
        ax.plot([0, 1], [0, 1], linestyle='--', color='grey', linewidth=1, label='Perfect calibration')
        ax.plot([r['confidence'] for r in rows], [r['accuracy'] for r in rows], marker='o', color='#46613a', label='Fine-tuned MobileNetV2')
        for r in rows:
            ax.annotate(str(r['count']), (r['confidence'], r['accuracy']), textcoords='offset points', xytext=(4, -10), fontsize=6)
        ax.set_xlabel('Mean confidence in bin', fontsize=8)
        ax.set_ylabel('Accuracy in bin', fontsize=8)
        ax.set_xlim(0.3, 1.02)
        ax.set_ylim(0.3, 1.02)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc='upper left')
        fig.tight_layout()
        fig.savefig(fig_dir / 'reliability_test.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
