"""Locust load test for the malaria detection API.

Floods POST /predict (heavy, runs the model) and GET /health (light)
so we can record latency and throughput while scaling the API across
different numbers of Uvicorn worker replicas.

Usage (API must be running first):
    locust -f locust/locustfile.py --host http://127.0.0.1:8000

Then open http://localhost:8089 and start a run. To point at a
specific image, set the LOCUST_IMAGE environment variable; otherwise
the file grabs any image already under test_samples/ or data/train/.
"""
import glob
import os

from locust import HttpUser, between, task

_candidates = glob.glob("test_samples/**/*.png", recursive=True)
_candidates += glob.glob("data/train/**/*.png", recursive=True)
SAMPLE = os.environ.get("LOCUST_IMAGE") or (
    _candidates[0] if _candidates else None)

if SAMPLE and os.path.exists(SAMPLE):
    with open(SAMPLE, "rb") as handle:
        IMAGE_BYTES = handle.read()
    print("Locust will send image:", SAMPLE)
else:
    IMAGE_BYTES = None
    print("WARNING: no sample image found - /predict will be skipped. "
          "Set LOCUST_IMAGE to an image path.")


class MalariaUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(3)
    def predict(self):
        if IMAGE_BYTES is None:
            return
        files = {"file": ("cell.png", IMAGE_BYTES, "image/png")}
        self.client.post("/predict", files=files, name="/predict")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
