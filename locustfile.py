"""Run: locust -f locustfile.py --host http://localhost:8000
Creates in-memory JPEG test payloads. Only test systems you own/control.
"""
from io import BytesIO
from PIL import Image
from locust import HttpUser, task, between

buffer = BytesIO()
Image.new('RGB', (224, 224), (145, 165, 90)).save(buffer, format='JPEG')
PAYLOAD = buffer.getvalue()

class PredictorUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def predict(self):
        self.client.post('/predict', files={'file': ('synthetic-load-test.jpg', PAYLOAD, 'image/jpeg')}, name='/predict')
