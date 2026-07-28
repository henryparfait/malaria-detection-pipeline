"""Self-contained Streamlit app for deployment (Streamlit Cloud).

Loads the model in-process (no separate API), so the whole thing runs
as a single app on a free host. Covers prediction, data insights
(static + live), bulk upload, and one-click retraining.

Local development still uses the FastAPI backend + ui/app.py; this
file is the deployment entrypoint and must live at the repo root.
"""
import os
import sqlite3
import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC)
import prediction  # noqa: E402
import retrain as retrainer  # noqa: E402
from preprocessing import CLASS_NAMES  # noqa: E402

TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
DB_PATH = os.path.join(BASE_DIR, "data", "uploads.db")

st.set_page_config(page_title="Malaria Detection",
                   page_icon=":microbe:", layout="wide")

# Static insights baked from the training-notebook evaluation.
CLASS_BALANCE = {"Parasitized": 13779, "Uninfected": 13779}
EVAL_METRICS = {"Accuracy": 0.9331, "Precision": 0.9099,
                "Recall": 0.9662, "F1": 0.9372, "ROC-AUC": 0.9804}
CONFUSION = [[1197, 133], [43, 1379]]  # rows = true, cols = predicted

st.session_state.setdefault("start_time", time.time())
st.session_state.setdefault("pred_log", [])


def init_storage():
    for name in CLASS_NAMES:
        os.makedirs(os.path.join(TRAIN_DIR, name), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS uploads ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, "
                "label TEXT, path TEXT, uploaded_at TEXT)")
    con.commit()
    con.close()


def save_uploads(label, files):
    dest = os.path.join(TRAIN_DIR, label)
    os.makedirs(dest, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    saved = 0
    for item in files:
        path = os.path.join(dest, item.name)
        with open(path, "wb") as out:
            out.write(item.getvalue())
        con.execute("INSERT INTO uploads (filename, label, path, "
                    "uploaded_at) VALUES (?, ?, ?, ?)",
                    (item.name, label, path,
                     datetime.utcnow().isoformat()))
        saved += 1
    con.commit()
    con.close()
    return saved


def uploaded_counts():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT label, COUNT(*) FROM uploads "
                       "GROUP BY label").fetchall()
    con.close()
    return {label: count for label, count in rows}


init_storage()

st.sidebar.title("Malaria Detection")
uptime = int(time.time() - st.session_state["start_time"])
st.sidebar.success("Model loaded")
st.sidebar.metric("Uptime (seconds)", uptime)

tab_pred, tab_insight, tab_train = st.tabs(
    ["Predict", "Insights", "Upload & Retrain"])

# ----------------------------- Predict -----------------------------
with tab_pred:
    st.header("Predict a single cell image")
    up = st.file_uploader("Upload a blood-smear cell image",
                          type=["png", "jpg", "jpeg"], key="pred_up")
    if up is not None:
        st.image(up, caption="Input image", width=250)
        if st.button("Run prediction", type="primary"):
            try:
                data = prediction.predict_bytes(up.getvalue())
                st.metric("Prediction", data["prediction"],
                          "{:.1f}% confidence".format(
                              data["confidence"] * 100))
                st.bar_chart(pd.DataFrame(
                    {"probability": data["probabilities"]}))
                st.session_state["pred_log"].append(data["prediction"])
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

# ----------------------------- Insights ----------------------------
with tab_insight:
    st.header("Data & model insights")

    st.subheader("1. The dataset is perfectly balanced")
    st.bar_chart(pd.DataFrame({"images": CLASS_BALANCE}))
    st.caption("About 13,779 images per class, so accuracy is a fair "
               "measure and no resampling was required.")

    st.subheader("2. Model performance by metric")
    st.bar_chart(pd.DataFrame({"score": EVAL_METRICS}))
    st.caption("Recall (0.97) stands out: the model rarely misses an "
               "infection, which is the priority in screening.")

    st.subheader("3. Where the model is right and wrong")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(np.array(CONFUSION), cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, CONFUSION[i][j], ha="center", va="center")
    st.pyplot(fig)
    st.caption("Most errors are parasitized cells called uninfected "
               "(133) - the failure mode to watch clinically.")

    st.subheader("Live activity")
    left, right = st.columns(2)
    uploaded = uploaded_counts()
    if uploaded:
        left.write("Images uploaded for retraining")
        left.bar_chart(pd.DataFrame({"uploaded": uploaded}))
    else:
        left.info("No images uploaded yet.")

    log = st.session_state["pred_log"]
    if log:
        counts = {c: log.count(c) for c in CLASS_NAMES}
        right.write("Predictions made this session")
        right.bar_chart(pd.DataFrame({"count": counts}))
    else:
        right.info("No predictions yet this session.")

# ------------------------- Upload & Retrain ------------------------
with tab_train:
    st.header("Upload data and retrain")

    st.subheader("Bulk upload")
    label = st.selectbox("Label for these images", CLASS_NAMES)
    ups = st.file_uploader("Upload multiple images",
                           type=["png", "jpg", "jpeg"],
                           accept_multiple_files=True, key="bulk_up")
    if st.button("Upload"):
        if not ups:
            st.warning("Choose at least one image first.")
        else:
            saved = save_uploads(label, ups)
            st.success("Saved {} images as {}.".format(saved, label))

    st.divider()
    st.subheader("Retrain the model")
    st.write("Fine-tunes the current model on the uploaded images.")
    epochs = st.slider("Epochs", 1, 10, 3)
    if st.button("Trigger retraining", type="primary"):
        with st.spinner("Retraining... this can take a few minutes."):
            try:
                result = retrainer.retrain(epochs=epochs)
                prediction._model = None  # reload new weights
                st.success("Retraining complete.")
                st.json(result)
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
