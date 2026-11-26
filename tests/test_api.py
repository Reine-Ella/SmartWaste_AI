import io
from fastapi.testclient import TestClient
from PIL import Image
from main import app


def payload():
    b=io.BytesIO()
    Image.new('RGB',(64,64),(150,35,70)).save(b,format='JPEG')
    return b.getvalue()


def test_health_and_status():
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        s=c.get('/status')
        assert s.status_code==200
        assert 'metrics' in s.json()


def test_upload_requires_admin_key():
    with TestClient(app) as c:
        r=c.post('/upload-training',data={'label':'plastic'},files=[('files',('x.jpg',payload(),'image/jpeg'))])
        assert r.status_code==401


def test_invalid_upload_image_rejected():
    with TestClient(app) as c:
        r=c.post('/upload-training',data={'label':'plastic'},headers={'X-Admin-Key':'local-demo-key'},files=[('files',('x.jpg',b'wrong','image/jpeg'))])
        assert r.status_code==400


def test_predict_missing_model_or_loaded():
    with TestClient(app) as c:
        r=c.post('/predict',files={'file':('sample.jpg',payload(),'image/jpeg')})
        assert r.status_code in (200,503)
