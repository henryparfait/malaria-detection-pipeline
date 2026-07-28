# Malaria Blood-Smear Detection — End-to-End ML Pipeline

A complete machine-learning pipeline that classifies blood-smear cell
images as **Parasitized** or **Uninfected**, deployed as a live web app
with prediction, data insights, bulk upload, and one-click retraining.
Built as a non-tabular (image) extension of a cervical-cancer risk
project, aimed at low-cost diagnostic screening in low-resource
settings.

## Live demo

- **Web app:** https://malaria-detection-pipeline-5mkq8jeukdhdvkz9fzkv4l.streamlit.app/
- **Video demo:** _add your YouTube link here_

> The live app sleeps after inactivity; the first visit may take a
> few seconds to wake, and the first prediction ~20-30s while the
> model loads.

## Project description

The model uses **MobileNetV2 transfer learning** (ImageNet weights,
frozen base) with a small classification head. Training applied data
augmentation, dropout regularization, the Adam optimizer, early
stopping, and learning-rate reduction. The dataset is the NIH malaria
cell-image set (27,558 images, evenly split between the two classes).

The system covers the full ML lifecycle: data acquisition,
preprocessing, model creation, evaluation, a prediction API, a web UI,
cloud deployment, load testing, and a retraining loop triggered from
newly uploaded data.

## Model performance (test set)

| Metric | Score |
|---|---|
| Accuracy | 0.933 |
| Precision | 0.910 |
| Recall | 0.966 |
| F1 | 0.937 |
| ROC-AUC | 0.980 |

Recall is deliberately the strongest metric: in a screening context,
missing an infection is the costliest error.

## Repository structure

```
malaria-detection-pipeline/
├── README.md
├── streamlit_app.py        # deployed app (Streamlit Cloud entrypoint)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── notebook/
│   └── malaria_detection.ipynb
├── src/
│   ├── preprocessing.py     # shared image preprocessing
│   ├── model.py             # architecture + load/save
│   ├── prediction.py        # single-image prediction
│   └── retrain.py           # fine-tune on uploaded data
├── api/
│   └── main.py              # FastAPI backend
├── ui/
│   ├── app.py               # local Streamlit UI (calls the API)
│   └── requirements.txt
├── locust/
│   └── locustfile.py        # load test
├── models/
│   ├── malaria_model.keras
│   ├── malaria_model.h5
│   ├── malaria_model.tflite
│   └── metadata.json
└── data/
    ├── train/               # uploaded images land here for retraining
    └── test/
```

## Setup

Requires Python 3.11 or 3.12 (for TensorFlow support).

```bash
# clone
git clone https://github.com/henryparfait/malaria-detection-pipeline.git
cd malaria-detection-pipeline

# virtual environment
python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Running locally

**1. Start the API (FastAPI):**

```bash
uvicorn api.main:app --reload
```

Interactive docs at http://127.0.0.1:8000/docs

**2. Start the UI (Streamlit), in a second terminal:**

```bash
streamlit run ui/app.py
```

Opens at http://localhost:8501 and talks to the API above.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Uptime and model status |
| POST | `/predict` | Classify one uploaded image |
| POST | `/upload` | Save bulk images (with a label) to disk + database |
| POST | `/retrain` | Fine-tune the model on uploaded data |
| GET | `/stats` | Uptime and uploaded-image counts |

## Retraining flow

1. Upload multiple images per class on the **Upload & Retrain** tab.
2. Images are saved to `data/train/<class>/` and logged to a SQLite
   database (`data/uploads.db`).
3. Clicking **Trigger retraining** loads the existing trained model as
   a pre-trained base and fine-tunes it on the uploaded images, then
   saves the updated model.

## Load test (Locust)

The API was flood-tested with Locust at 20 concurrent users while
scaling the number of Uvicorn worker replicas. (Docker was
unavailable in the local environment, so replicas were run as Uvicorn
workers; the experiment demonstrates the same horizontal-scaling
behavior as multiple containers.)

| Workers | Throughput (req/s) | `/predict` median (ms) | `/predict` 95%ile (ms) | Failures |
|---|---|---|---|---|
| 1 | 10.1 | 1200 | 1700 | 0 |
| 2 | 11.7 | 1000 | 3100 | 0 |
| 3 | 13.3 | 910 | 2200 | 0 |

From 1 to 3 workers, throughput rose ~32% and median latency fell
~24%, with zero failures — the expected horizontal-scaling result.
CPU inference plus per-worker model loading makes the tail latency
(95th/99th percentile) noisier than the median.

To reproduce:

```bash
# terminal 1 (vary --workers across 1, 2, 3)
uvicorn api.main:app --workers 1 --port 8000
# terminal 2
locust -f locust/locustfile.py --host http://127.0.0.1:8000
# then open http://localhost:8089
```

## Tech stack

TensorFlow / Keras (MobileNetV2), FastAPI, Streamlit, Locust, SQLite,
Docker. Model trained on Google Colab (GPU); deployed on Streamlit
Community Cloud.
