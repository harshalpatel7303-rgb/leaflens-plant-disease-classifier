import base64
import io
import os
import warnings
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
from inference import predict

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024

@app.errorhandler(413)
def too_large(error):
    return render_template('index.html', error='Upload is too large. Maximum request size is 8 MB.'), 413

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'GET':
        return render_template('index.html')
    upload = request.files.get('image')
    if not upload or not upload.filename:
        return render_template('index.html', error='Please choose a leaf image.'), 400
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(upload.stream) as source:
                if source.format not in {'JPEG', 'PNG', 'WEBP'}:
                    raise ValueError('Unsupported format')
                source.load()
                image = source.convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return render_template('index.html', error='Invalid image. Upload a readable JPEG, PNG or WebP image below 20 megapixels.'), 400
    result = predict(image)
    preview = image.copy()
    preview.thumbnail((720, 720))
    buffer = io.BytesIO()
    preview.save(buffer, format='JPEG', quality=85)
    return render_template('index.html', result=result, preview=base64.b64encode(buffer.getvalue()).decode('ascii'))

if __name__ == '__main__':
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', 5000)), debug=False)
