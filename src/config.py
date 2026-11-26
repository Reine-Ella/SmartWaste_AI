from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
IMAGE_SIZE = (224, 224)
MODEL_PATH = MODELS / 'smartwaste_model.keras'
META_PATH = MODELS / 'metadata.json'
ADMIN_KEY = os.getenv('SMARTWASTE_ADMIN_KEY', 'local-demo-key')
for directory in (DATA, MODELS, RESULTS):
    directory.mkdir(parents=True, exist_ok=True)
