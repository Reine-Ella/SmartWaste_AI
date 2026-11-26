import numpy as np
from src.config import CLASSES
from src.preprocessing import image_tensor

def predict_bytes(model, image_bytes: bytes):
    arr = image_tensor(image_bytes)
    scores = np.asarray(model.predict(arr, verbose=0)[0], dtype=float)
    idx = int(np.argmax(scores))
    return {
        'prediction': CLASSES[idx],
        'confidence': round(float(scores[idx]), 6),
        'scores': {cls: round(float(value), 6) for cls, value in zip(CLASSES, scores)},
    }
