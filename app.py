import os
import io
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model

MODEL_PATH = os.environ.get('MODEL_PATH', 'multi_column_glaucoma_best.h5')

app = Flask(__name__)


def load_glaucoma_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    model = load_model(path)
    return model


def preprocess_image(image_bytes, target_size=(256, 256)):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize(target_size)
    arr = np.asarray(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


model = None
try:
    model = load_glaucoma_model(MODEL_PATH)
    print('Model loaded from', MODEL_PATH)
except Exception as e:
    print('Warning: could not load model at startup:', e)


@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        try:
            model = load_glaucoma_model(MODEL_PATH)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    img_bytes = file.read()
    x = preprocess_image(img_bytes, target_size=(256, 256))
    prob = float(model.predict(x)[0][0])
    label = int(round(prob))
    return jsonify({'probability': prob, 'label': label})


@app.route('/', methods=['GET'])
def index():
    return 'Glaucoma multi-column prediction API. POST /predict with form-data image file.'


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
