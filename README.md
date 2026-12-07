# LeafLens — Plant disease classification

[![CI](https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/harshalpatel7303-rgb/leaflens-plant-disease-classifier/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/harshalpatel7303-rgb/leaflens-plant-disease-classifier)

Deep Learning Applications (CMP020L016), Milestone 3: the application and its testing.

**Report:** [Milestone 3 report (PDF)](report/AQB405_M3_report.pdf) · [Word version](report/AQB405_M3_report.docx)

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
| `templates/index.html`, `static/style.css` | Browser interface |
| `notebooks/plant_disease_training.ipynb` | Main Colab notebook: data, baseline, training, fine-tuning, evaluation, export |
| `notebooks/notebook_parity.ipynb` | Colab notebook for the notebook-vs-app parity check |
| `verify.py` | Parity, unseen-input and invalid-input checks against real photos |
| `scripts/m3_evidence.py`, `evidence/milestone3_results.json` | Script and recorded results for the Milestone 3 parity, invalid-input and timing evidence |
| `tests/` | Automated smoke tests (run on every push by GitHub Actions) |
| `.devcontainer/` | Configuration to run the app in GitHub Codespaces |
| `report/` | Milestone 3 report (PDF and Word) |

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

## Data, model and references

- Dataset: Plant Disease Recognition Dataset (Healthy / Powdery / Rust). Kaggle, R. Rashik. It is **not** included in this repository.
- Model: MobileNetV2 (Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018). It was pretrained on ImageNet through Torchvision and fine-tuned in `notebooks/plant_disease_training.ipynb`.
- Seed: 42 (set in the notebook and in `config.json`).
