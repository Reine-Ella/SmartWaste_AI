"""SmartWaste AI FastAPI backend; run uvicorn main:app --reload."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
import io
import os
import time
import uuid
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image
from src.config import ADMIN_KEY, CLASSES, DATA, MODEL_PATH, META_PATH, RESULTS
from src.preprocessing import decode_image, MAX_BYTES

state_lock = Lock()
model_lock = Lock()
_model = None
started = time.monotonic()
counts = {'requests': 0, 'errors': 0, 'last_latency_ms': None}
job = {'state': 'idle', 'message': 'No retraining job started'}


def _load_model():
    global _model
    if MODEL_PATH.exists():
        import tensorflow as tf
        loaded = tf.keras.models.load_model(str(MODEL_PATH))
        with model_lock:
            _model = loaded
        return True
    return False

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield

app = FastAPI(title='SmartWaste AI', version='1.0', lifespan=lifespan)


def require_admin(key):
    if key != ADMIN_KEY:
        raise HTTPException(401, 'Invalid admin key')

@app.get('/health')
def health():
    with model_lock:
        ready = _model is not None
    return {'status': 'ok', 'model_loaded': ready, 'uptime_seconds': int(time.monotonic() - started)}

@app.get('/status')
def status():
    import json
    metadata = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    with state_lock:
        metrics = dict(counts)
        current_job = dict(job)
    return {'model_loaded': _model is not None, 'uptime_seconds': int(time.monotonic()-started),
            'metrics': metrics, 'training': current_job, 'metadata': metadata, 'classes': CLASSES}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    global _model
    start = time.perf_counter()
    try:
        data = await file.read(MAX_BYTES + 1)
        try:
            decode_image(data)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with model_lock:
            model = _model
        if model is None:
            raise HTTPException(503, 'Model not trained. Run python -m src.train first, then restart API.')
        from src.prediction import predict_bytes
        result = predict_bytes(model, data)
        return result
    except Exception:
        with state_lock:
            counts['errors'] += 1
        raise
    finally:
        with state_lock:
            counts['requests'] += 1
            counts['last_latency_ms'] = round((time.perf_counter()-start)*1000, 2)

@app.post('/upload-training')
async def upload_training(label: str = Form(...), files: list[UploadFile] = File(...),
                          x_admin_key: str | None = Header(default=None)):
    require_admin(x_admin_key)
    if label not in CLASSES:
        raise HTTPException(400, 'Class must be one of: ' + ', '.join(CLASSES))
    if len(files) > 40:
        raise HTTPException(400, 'Upload at most 40 files per request')
    target_dir = DATA / 'incoming' / label
    target_dir.mkdir(parents=True, exist_ok=True)
    validated = []
    for file in files:
        content = await file.read(MAX_BYTES + 1)
        try:
            picture = decode_image(content)
        except ValueError as exc:
            raise HTTPException(400, f'{file.filename}: {exc}') from exc
        validated.append(picture)
    saved = []
    for picture in validated:
        name = f'{uuid.uuid4().hex}.jpg'
        picture.save(target_dir / name, 'JPEG', quality=92)
        saved.append(name)
    return {'saved_count': len(saved), 'label': label, 'saved_names': saved}


def _retraining_worker(epochs):
    try:
        from src.retraining import retrain_and_promote
        result = retrain_and_promote(epochs=epochs)
        if result['promoted']:
            _load_model()
        with state_lock:
            job.update(state='complete', message='Retraining completed', result=result)
    except Exception as exc:
        with state_lock:
            job.update(state='failed', message=f'{type(exc).__name__}: {exc}')

@app.post('/retrain')
def trigger_retraining(epochs: int = 4, x_admin_key: str | None = Header(default=None)):
    require_admin(x_admin_key)
    if not 1 <= epochs <= 30:
        raise HTTPException(400, 'epochs must be 1..30')
    if not MODEL_PATH.exists():
        raise HTTPException(400, 'First train the baseline model')
    if not any((DATA / 'incoming' / cls).glob('*.jpg') for cls in CLASSES):
        raise HTTPException(400, 'First upload labeled training images')
    with state_lock:
        if job['state'] == 'running':
            raise HTTPException(409, 'Retraining already in progress')
        job.clear()
        job.update(state='running', message='Retraining in background', started_utc=datetime.now(timezone.utc).isoformat())
    Thread(target=_retraining_worker, args=(epochs,), daemon=True).start()
    return {'state': 'running', 'message': 'Check GET /status for progress'}
