"""FastAPI backend for the malaria detection pipeline.

Endpoints:
  GET  /          - basic info
  GET  /health    - uptime and model status
  POST /predict   - classify one uploaded image
  POST /upload    - save bulk images (with a label) for retraining
  POST /retrain   - fine-tune the model on uploaded data
  GET  /stats     - uptime + uploaded-image counts (for the UI)
"""
import os
import sqlite3
import sys
import time
from datetime import datetime
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import prediction  # noqa: E402
import retrain as retrainer  # noqa: E402
from preprocessing import CLASS_NAMES  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
DB_PATH = os.path.join(BASE_DIR, "data", "uploads.db")

app = FastAPI(title="Malaria Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"])

START_TIME = time.time()


def _init_storage():
    """Create the train folders and the SQLite upload log."""
    for name in CLASS_NAMES:
        os.makedirs(os.path.join(TRAIN_DIR, name), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS uploads ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "filename TEXT, label TEXT, path TEXT, uploaded_at TEXT)")
    con.commit()
    con.close()


_init_storage()


@app.get("/")
def root():
    return {"message": "Malaria Detection API",
            "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        return prediction.predict_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/upload")
async def upload(label: str = Form(...),
                 files: List[UploadFile] = File(...)):
    if label not in CLASS_NAMES:
        raise HTTPException(
            status_code=400,
            detail="label must be one of {}".format(CLASS_NAMES))

    dest = os.path.join(TRAIN_DIR, label)
    os.makedirs(dest, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    saved = 0
    for item in files:
        data = await item.read()
        path = os.path.join(dest, item.filename)
        with open(path, "wb") as out:
            out.write(data)
        con.execute(
            "INSERT INTO uploads (filename, label, path, uploaded_at) "
            "VALUES (?, ?, ?, ?)",
            (item.filename, label, path, datetime.utcnow().isoformat()))
        saved += 1
    con.commit()
    con.close()
    return {"saved": saved, "label": label}


@app.post("/retrain")
def trigger_retrain(epochs: int = 3):
    try:
        result = retrainer.retrain(epochs=epochs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    prediction._model = None  # force reload of the new weights
    return {"status": "retrained", **result}


@app.get("/stats")
def stats():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT label, COUNT(*) FROM uploads GROUP BY label").fetchall()
    con.close()
    return {
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "classes": CLASS_NAMES,
        "uploaded_counts": {label: count for label, count in rows},
    }
