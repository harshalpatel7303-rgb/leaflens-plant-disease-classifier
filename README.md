# LeafLens — Plant disease classification

[![CI](https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/harshalpatel7303-rgb/leaflens-plant-disease-classifier)

Deep Learning Applications (CMP-L016-0), final portfolio (Milestone 4).

| | Link |
|---|---|
| Final report (IEEE, Milestone 4) | [PDF](report/Harshal_A00072757_M4_final_report.pdf) · [Word](report/Harshal_A00072757_M4_final_report.docx) |
| Training notebook (Colab) | [ADD COLAB NOTEBOOK LINK] · copy in this repo: [`notebooks/plant_disease_training.ipynb`](notebooks/plant_disease_training.ipynb) |
| Demonstration video | [ADD UNLISTED YOUTUBE VIDEO LINK] |
| Milestone 3 report | [PDF](report/AQB405_M3_report.pdf) · [Word](report/AQB405_M3_report.docx) |

**Headline result:** fine-tuned MobileNetV2 reaches **96.7% accuracy and macro-F1 0.967** on the dataset's official test split (150 images, 50 per class), against 73.3% for a colour-histogram + logistic-regression baseline and 33.3% for the majority class. Expected calibration error 0.023 (10 bins).

LeafLens is a Flask web application that classifies a leaf photograph as **Healthy**, **Powdery** or **Rust**. It uses a fine-tuned **MobileNetV2** (PyTorch) and shows the predicted class, its confidence and all three class probabilities. It runs on CPU and needs no internet once installed.

> It is an educational tool, not a plant diagnosis.

## Repository contents

| Path | Purpose |
|---|---|
| `app.py` | Flask route: receives the upload, validates it and renders the result |
| `inference.py` | Rebuilds MobileNetV2, loads the weights, preprocesses the image and returns probabilities |
| `best_model.pth` | Trained MobileNetV2 state dictionary exported from Colab |
| `classes.json` | Class index → label mapping (`0` Healthy, `1` Powdery, `2` Rust) |
| `config.json` | Image size, normalisation and preprocessing used in training |
| `templates/index.html`, `static/` | Browser interface (CSS, a small progressive-enhancement script, self-hosted fonts) |
| `notebooks/plant_disease_training.ipynb` | Main Colab notebook: data, baseline, training, fine-tuning, evaluation, export |
| `notebooks/notebook_parity.ipynb` | Colab notebook for the notebook-vs-app parity check |
| `verify.py` | Parity, unseen-input and invalid-input checks against real photos |
| `scripts/m3_evidence.py`, `evidence/milestone3_results.json` | Script and recorded results for the Milestone 3 parity, invalid-input and timing evidence |
| `scripts/m4_evaluation.py`, `evidence/milestone4_results.json` | CPU re-evaluation of the exported model (test and validation metrics, confusion matrix, calibration, errors) and the majority and colour-histogram baselines |
| `scripts/m4_leakage_check.py`, `evidence/milestone4_leakage.json` | Exact (MD5) and near-duplicate (difference-hash) check across the Train/Validation/Test splits |
| `tests/` | Automated smoke tests (run on every push by GitHub Actions) |
| `.devcontainer/` | Configuration to run the app in GitHub Codespaces |
| `report/` | Final Milestone 4 report, the video script and the Milestone 3 report |

## Design

```
Browser (templates/index.html)
   │  POST image
   ▼
Flask route (app.py) ── validates file type, size, readability
   │  PIL image
   ▼
Inference module (inference.py) ── resize 224×224, ImageNet normalisation
   │  tensor                         reads config.json + classes.json
   ▼
MobileNetV2 (best_model.pth) ── softmax probabilities → back to the browser
```

## How to run

Requires Python 3.11–3.13. Use the exact commands below from a clean clone.

### macOS / Linux

```bash
git clone https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier.git
cd leaflens-plant-disease-classifier
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

### Windows (PowerShell)

```powershell
git clone https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier.git
cd leaflens-plant-disease-classifier
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Then open **http://127.0.0.1:5000**, choose a JPEG, PNG or WebP leaf photo and click **Analyse leaf**. Stop the server with `Ctrl+C`.

**macOS tip:** if you see "Port 5000 is in use", AirPlay Receiver is already using that port. Start the app on another port with `PORT=5001 .venv/bin/python app.py` and open http://127.0.0.1:5001.

The installation step downloads CPU-only PyTorch. After that, the app runs fully offline. It does no training and downloads no models at runtime.

### Run in the browser with GitHub Codespaces (no local install)

1. Click the **Open in GitHub Codespaces** badge above, or go to **Code → Codespaces → Create codespace on main**.
2. Wait for the container to build. It installs `requirements.txt` automatically and then starts `python app.py`.
3. When the "port 5000" pop-up appears, click **Open in Browser**. You can also open the **Ports** tab and click the globe icon next to port 5000.

If the app is not running, type `python app.py` in the Codespaces terminal.

## Testing

### Automated tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -v
```

These tests check that the app starts, that a prediction returns three probabilities that sum to 1, that the result shows the honest-use statement, and that invalid input (a text file, a corrupt JPEG, no file) gets an error message instead of crashing. They use generated images, so they do **not** measure accuracy. GitHub Actions runs them on every push.

### Recorded Milestone 3 results

`evidence/milestone3_results.json` contains the results reported in the Milestone 3 document. They were produced by `scripts/m3_evidence.py` and show:

- **Parity:** the notebook's own preprocessing and model code and the Flask app give identical probabilities (difference 0.000) on one held-out test image per class.
- **Invalid input:** a text file, a corrupt JPEG and an empty request each return HTTP 400 with a message.
- **CPU time:** a mean of 53.7 ms per prediction over 20 runs on an Apple M3 Pro, using 2 threads.

To regenerate them (this needs the dataset's `Test/Test` folder, which is not in this repo):

```bash
.venv/bin/python scripts/m3_evidence.py . "/path/to/Test/Test" evidence/milestone3_results.json
```

### Milestone 3 evidence with your own photographs

Put your own photos in an `inputs/` folder. Git ignores this folder, and dataset images must never be committed. Then run:

```bash
.venv/bin/python verify.py --parity inputs/p1.jpg inputs/p2.jpg inputs/p3.jpg --unseen inputs/u1.jpg inputs/u2.jpg inputs/u3.jpg
```

- **Parity:** run `notebooks/notebook_parity.ipynb` in Colab with the same three parity images. Compare each probability with `evidence/local_results.json` to three decimal places.
- **Unseen inputs:** use three leaf photos that are not from the training dataset, and record where each came from.
- **Invalid input:** `verify.py` also posts a text file, a corrupt JPEG and an empty request.
- **CPU time:** reported in the app under each result and in `local_results.json`.

### Milestone 4 evaluation

These need scikit-learn and matplotlib as well (`pip install scikit-learn matplotlib`) and the extracted Kaggle archive, which contains `Train/Train`, `Validation/Validation` and `Test/Test`:

```bash
.venv/bin/python scripts/m4_evaluation.py --data "/path/to/archive" --out evidence/milestone4_results.json --figures figures
.venv/bin/python scripts/m4_leakage_check.py --data "/path/to/archive" --out evidence/milestone4_leakage.json
```

## Data, model and references

- **Dataset:** R. Rahman, *Plant disease recognition dataset* (Healthy / Powdery / Rust), Kaggle, 2021: https://www.kaggle.com/datasets/rashikrahmanpritom/plant-disease-recognition-dataset. **Licence: CC0 1.0 (public domain).** The official Train/Validation/Test split was used unchanged (1,322 / 60 / 150 images). The dataset is **not** included in this repository.
- **Model:** MobileNetV2 (Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018), pretrained on ImageNet through Torchvision and fine-tuned in `notebooks/plant_disease_training.ipynb`.
- **Seed:** 42 (set in the notebook, in `config.json` and in the evaluation scripts).

## Attribution of reused code

- The model definition and the ImageNet weights come from **Torchvision** (`torchvision.models.mobilenet_v2`, BSD-3-Clause). The training loop, evaluation and Flask code follow the standard patterns in the PyTorch and Flask documentation.
- The interface fonts in `static/fonts/` (Newsreader and Hanken Grotesk, from Google Fonts) are under the SIL Open Font License and are self-hosted so that the app works offline.
- An AI assistant (Claude, Anthropic) helped redesign the interface, write the Milestone 4 evaluation scripts and format the reports. The declaration is in Appendix A of the final report.
