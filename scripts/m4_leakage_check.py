"""Milestone 4 evidence: look for the same photograph in more than one split.

Exact duplicates are found with an MD5 of the file bytes; near duplicates with a
64-bit difference hash (dHash) of a 9x8 greyscale thumbnail, flagged when the
Hamming distance is 4 bits or fewer.

Usage:
    python scripts/m4_leakage_check.py --data "/path/to/archive" --out evidence/milestone4_leakage.json
"""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
SPLITS = ('Train', 'Validation', 'Test')


def dhash(path):
    with Image.open(path) as image:
        small = np.asarray(image.convert('L').resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='evidence/milestone4_leakage.json')
    parser.add_argument('--threshold', type=int, default=4)
    args = parser.parse_args()
    root = Path(args.data)
    files = {s: [p for p in (root / s / s).rglob('*') if p.suffix.lower() in EXTS] for s in SPLITS}
    md5 = {s: {hashlib.md5(p.read_bytes()).hexdigest(): p for p in files[s]} for s in SPLITS}
    hashes = {s: [(dhash(p), p) for p in files[s]] for s in SPLITS}
    report = {'counts': {s: len(files[s]) for s in SPLITS}, 'threshold_bits': args.threshold, 'pairs': {}}
    for a, b in combinations(SPLITS, 2):
        exact = sorted(set(md5[a]) & set(md5[b]))
        near = []
        for ha, pa in hashes[a]:
            for hb, pb in hashes[b]:
                if bin(ha ^ hb).count('1') <= args.threshold:
                    near.append([f'{pa.parent.name}/{pa.name}', f'{pb.parent.name}/{pb.name}', bin(ha ^ hb).count('1')])
        report['pairs'][f'{a}-{b}'] = {'exact_duplicates': len(exact), 'near_duplicates': len(near), 'near_examples': near[:10]}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'near_examples'} for k, v in report['pairs'].items()}, indent=2))


if __name__ == '__main__':
    main()
