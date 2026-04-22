import io
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

CLASS_LABELS = [
    'Aloe Vera', 'Banana', 'Bilimbi', 'Cantaloupe', 'Cassava',
    'Coconut', 'Corn', 'Cucumber', 'Curcuma', 'Eggplant',
    'Galangal', 'Ginger', 'Guava', 'Kale', 'Long Beans',
    'Mango', 'Melon', 'Orange', 'Paddy', 'Papaya',
    'Peper Chili', 'Pineapple', 'Pomelo', 'Shallot', 'Soybeans',
    'Spinach', 'Sweet Potatoes', 'Tobacco', 'Water Apple', 'Watermelon'
]

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_PATH = r'C:\code\standalone\model\vegetable_classifier.onnx'

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)
    return arr[np.newaxis, ...]


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


@app.post('/classify')
async def classify(file: UploadFile = File(...)):
    image_bytes = await file.read()
    tensor = preprocess(image_bytes)
    logits = session.run(None, {input_name: tensor})[0][0]
    probs = softmax(logits)
    top5_idx = probs.argsort()[::-1][:5]
    return {
        'label': CLASS_LABELS[top5_idx[0]],
        'confidence': float(probs[top5_idx[0]]),
        'top5': [
            {'label': CLASS_LABELS[i], 'confidence': float(probs[i])}
            for i in top5_idx
        ]
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
