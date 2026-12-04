"""Milestone 3 evidence: notebook-vs-app parity, invalid inputs and CPU timing.

Runs the training notebook's own preprocessing and model cells (7, 22, 24, 37) with the
exported weights, compares them with the Flask app on one held-out test image per class,
posts invalid uploads, and times 20 predictions after a warm-up.

Usage (from the repository root):
    python scripts/m3_evidence.py . "/path/to/dataset/Test/Test" evidence/milestone3_results.json
"""
import sys, json, io, re, statistics, platform, subprocess
from pathlib import Path
from time import perf_counter
APP = Path(sys.argv[1]); TEST = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(APP))
import torch, torch.nn as nn
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
# ---- notebook code (cells 7, 22, 24, 37), executed verbatim except pretrained=False ----
nb = json.load(open(APP/'notebooks/plant_disease_training.ipynb'))
src = lambda i: ''.join(nb['cells'][i]['source'])
ns = dict(torch=torch, nn=nn, transforms=transforms, models=models, MobileNet_V2_Weights=MobileNet_V2_Weights)
exec("IMAGE_SIZE = 224\nNUM_CLASSES = 3\nCLASS_NAMES = ['Healthy','Powdery','Rust']", ns)
exec(src(22), ns); exec(src(24), ns)
exec(src(37).split('model = build_model')[0], ns)
nbmodel = ns['build_model'](pretrained=False)
nbmodel.load_state_dict(torch.load(APP/'best_model.pth', map_location='cpu', weights_only=True)); nbmodel.eval()
def notebook_probs(path):
    with Image.open(path) as im, torch.inference_mode():
        p = nbmodel(ns['eval_transform'](im.convert('RGB')).unsqueeze(0)).softmax(1)[0].tolist()
    return dict(zip(ns['CLASS_NAMES'], p))
# ---- application ----
from app import app
from inference import predict
client = app.test_client()
def app_probs(path):
    data = path.read_bytes()
    r = client.post('/', data={'image': (io.BytesIO(data), path.name)})
    html = r.data.decode()
    shown = dict(re.findall(r'<div class="metric"><span>(\w+)</span><strong>([\d.]+)%</strong>', html))
    with Image.open(path) as im: raw = predict(im)['probabilities']
    return r.status_code, raw, {k: float(v)/100 for k, v in shown.items()}
res = {'parity': [], 'invalid': [], 'timing': {}}
for cls in ['Healthy', 'Powdery', 'Rust']:
    f = sorted((TEST/cls).iterdir())[0]
    nbp = notebook_probs(f); code, raw, shown = app_probs(f)
    err = max(abs(nbp[k]-raw[k]) for k in nbp)
    res['parity'].append(dict(file=f.name, true_class=cls, notebook=nbp, app=raw, app_displayed=shown,
                              http=code, max_abs_diff=err, match_3dp=all(round(nbp[k],3)==round(raw[k],3) for k in nbp)))
for name, data in [('notes.txt', b'plain text, not an image'), ('broken.jpg', b'\xff\xd8\xff broken')]:
    r = client.post('/', data={'image': (io.BytesIO(data), name)})
    res['invalid'].append(dict(input=name, http=r.status_code, message=re.search(r'class="error">([^<]*)', r.data.decode()).group(1)))
r = client.post('/', data={})
res['invalid'].append(dict(input='no file selected', http=r.status_code, message=re.search(r'class="error">([^<]*)', r.data.decode()).group(1)))
f = sorted((TEST/'Rust').iterdir())[0]
with Image.open(f) as im: im = im.convert('RGB')
predict(im)
t = [predict(im)['time_ms'] for _ in range(20)]
cpu = subprocess.run(['sysctl','-n','machdep.cpu.brand_string'],capture_output=True,text=True).stdout.strip()
res['timing'] = dict(image=f.name, size=list(im.size), runs=20, warmup=1, mean_ms=statistics.mean(t), median_ms=statistics.median(t),
                     min_ms=min(t), max_ms=max(t), cpu=cpu, threads=torch.get_num_threads(), python=platform.python_version(), torch=torch.__version__)
OUT.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
