"""Run on three real leaf photographs for parity, and three external photographs for unseen tests."""
import argparse, json, io
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms
from inference import predict, BASE, LABELS

def reference_model():
    # Independent reconstruction of notebook cells 24, 37 and 75.
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
    model.load_state_dict(torch.load(BASE/'best_model.pth', map_location='cpu', weights_only=True))
    return model.eval()

def reference(model, image):
    transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with torch.inference_mode():
        return model(transform(image.convert('RGB')).unsqueeze(0)).softmax(1)[0].tolist()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parity', nargs=3, required=True)
    parser.add_argument('--unseen', nargs=3, required=True)
    parser.add_argument('--output', default='evidence/local_results.json')
    args = parser.parse_args()
    from app import app
    model = reference_model()
    results = {'parity': [], 'unseen': [], 'invalid': []}
    with app.test_client() as client:
        assert client.get('/').status_code == 200
        for group in ('parity','unseen'):
            for path in getattr(args, group):
                with Image.open(path) as image:
                    expected = reference(model, image)
                    actual = predict(image)
                with open(path,'rb') as f:
                    response = client.post('/', data={'image':(io.BytesIO(f.read()),Path(path).name)})
                assert response.status_code == 200
                for value in actual['probabilities'].values():
                    assert f'{value*100:.2f}%'.encode() in response.data
                error = max(abs(a-b) for a,b in zip(expected,actual['probabilities'].values()))
                row = {'file':Path(path).name, **actual, 'http_status':response.status_code}
                if group == 'parity':
                    row.update(reference=dict(zip(LABELS,expected)),max_abs_error=error,passed=error<0.0005)
                    assert row['passed']
                results[group].append(row)
        for name,data in [('wrong.txt',b'not an image'),('broken.jpg',b'broken JPEG')]:
            response=client.post('/',data={'image':(io.BytesIO(data),name)})
            assert response.status_code==400 and b'Invalid image' in response.data
            results['invalid'].append({'file':name,'http_status':response.status_code})
        response=client.post('/',data={})
        assert response.status_code==400
        results['invalid'].append({'file':'missing','http_status':response.status_code})
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__': main()
