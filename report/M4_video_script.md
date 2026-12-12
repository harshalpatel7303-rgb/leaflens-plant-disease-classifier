# Milestone 4 video script (target 12–13 minutes)

**Rules:**
- The video must run 10–15 minutes.
- Show the app being started live and used.
- Include an unseen input and an explained failure.
- Upload it to YouTube as **Unlisted**, not Private.
- Open the link in a private or incognito window to test it, then paste it into the report (first page), the README and the Moodle box.

**Before you record:**
- Close other apps and make the terminal font large.
- Have these files on the desktop in a folder called `demo`:
  - two or three of your own leaf photos (`U1`–`U3` from Milestone 3);
  - the Powdery test image `9ff7d2a548203c4b.jpg` from `Test/Test/Powdery`;
  - a flower photo, for example `hibiscus_00002.jpg`;
  - a text file renamed `notes.txt`.
- Delete any old `.venv` in the cloned folder so the clean install can be shown, or record the clone step beforehand and cut it.

| Time | Show on screen | Say (in your own words) |
|---|---|---|
| 0:00–0:45 | Title slide or the report's first page | Name, student ID, module. The problem: growers need an early warning for powdery mildew and rust. What LeafLens does: one leaf photo in, Healthy / Powdery / Rust out, on a laptop CPU, offline. |
| 0:45–2:00 | Kaggle dataset page, then the notebook's class-count table and sample-image cell | Dataset by R. Rahman, CC0 licence, 1,532 images, official split 1,322 / 60 / 150. Classes are nearly balanced. The leakage check found no duplicate photos across splits. Explain why the project moved from PlantVillage/EfficientNet (Milestone 1) to this dataset and MobileNetV2. |
| 2:00–4:00 | Notebook: preprocessing, the two experiments, training curves | 224×224 resize, ImageNet normalisation, augmentation on training images only. Frozen backbone (lr 1e-3) against fine-tuning `features[14:]` (lr 1e-4). Selection by validation loss (0.0990 against 0.0077); the test set was used once. |
| 4:00–5:30 | Report Table III, Table IV and the confusion matrix | Test: 96.7% accuracy, macro-F1 0.967, against 73.3% for the colour histogram and 33.3% for the majority class. Healthy recall 1.00 but precision 0.93: four Powdery leaves were called Healthy. ECE 0.023. |
| 5:30–7:00 | **Terminal, live:** `git clone …`, `cd`, `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `PORT=5055 .venv/bin/python app.py` | Following the README exactly from a clean clone. CPU-only PyTorch. Optionally turn Wi-Fi off now to show that it runs offline. |
| 7:00–8:00 | Browser at http://127.0.0.1:5055; upload a held-out Healthy test image | Walk through the page: the upload, the result, the confidence, all three probabilities, the CPU time and the "educational tool" statement. |
| 8:00–9:30 | **Unseen input:** upload your own leaf photos U1–U3 | These photos are not from the dataset. Read out each prediction and its confidence (for example, Rust at 78.5%). Note that the confidence is lower than on test images, which shows the domain shift. |
| 9:30–11:00 | **Explained failure 1:** upload the hibiscus flower. **Explained failure 2:** upload `9ff7d2a548203c4b.jpg` | The flower is forced into Rust at about 51%, because the model is closed-set and cannot say "not a leaf". The Powdery leaf has faint mildew and is called Healthy with 99.8% confidence, so a confidence threshold would not catch it. Fixes: a rejection threshold or "other" class, more faint-mildew examples, and field data such as PlantDoc. |
| 11:00–11:45 | Upload `notes.txt`, then click Analyse with no file | Invalid input returns a clear message (HTTP 400) and the app does not crash. |
| 11:45–12:30 | Terminal: `.venv/bin/python -m pip install -r requirements-dev.txt` then `.venv/bin/python -m pytest -v`; GitHub Actions page | Six automated tests pass. Parity: the app matches the notebook to three decimal places. The mean CPU time is 53.7 ms. |
| 12:30–13:15 | README / report conclusion | Limitations: a small test set (150 images), three classes only, and over-confident misses. Future work: a rejection threshold, PlantDoc testing, and saliency maps. Thank the viewer. |
