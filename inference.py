import json
from pathlib import Path
from time import perf_counter
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent
CONFIG = json.loads((BASE / 'config.json').read_text())
MAPPING = json.loads((BASE / 'classes.json').read_text())
LABELS = [MAPPING[str(i)] for i in range(CONFIG['num_classes'])]
assert LABELS == CONFIG['class_names']
torch.manual_seed(CONFIG['seed'])
torch.set_num_threads(2)
MODEL = models.mobilenet_v2(weights=None)
MODEL.classifier[1] = nn.Linear(MODEL.classifier[1].in_features, len(LABELS))
MODEL.load_state_dict(torch.load(BASE / 'best_model.pth', map_location='cpu', weights_only=True))
MODEL.eval()
TRANSFORM = transforms.Compose([
    transforms.Resize(tuple(CONFIG['image_size'])), transforms.ToTensor(),
    transforms.Normalize(CONFIG['normalisation']['mean'], CONFIG['normalisation']['std'])
])
Image.MAX_IMAGE_PIXELS = 20_000_000

def predict(image):
    start = perf_counter()
    tensor = TRANSFORM(image.convert('RGB')).unsqueeze(0)
    with torch.inference_mode():
        probabilities = MODEL(tensor).softmax(dim=1)[0].tolist()
    elapsed = (perf_counter() - start) * 1000
    index = max(range(len(LABELS)), key=probabilities.__getitem__)
    return {'label': LABELS[index], 'confidence': probabilities[index],
            'probabilities': dict(zip(LABELS, probabilities)), 'time_ms': elapsed}
