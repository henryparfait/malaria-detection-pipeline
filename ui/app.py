"""Streamlit UI for the malaria detection pipeline.

Talks to the FastAPI backend (default http://127.0.0.1:8000) and
covers prediction, data insights (static + live), bulk upload, and
one-click retraining.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Malaria Detection",
                   page_icon=":microbe:", layout="wide")

DEFAULT_API = "http://127.0.0.1:8000"
CLASSES = ["Parasitized", "Uninfected"]

# Static insights baked from the training-notebook evaluation.
# Update these if you retrain and re-evaluate the model.
CLASS_BALANCE = {"Parasitized": 13779, "Uninfected": 13779}
EVAL_METRICS = {"Accuracy": 0.9331, "Precision": 0.9099,
                "Recall": 0.9662, "F1": 0.9372, "ROC-AUC": 0.9804}
CONFUSION = [[1197, 133], [43, 1379]]  # rows = true, cols = predicted


def api_url():
    return st.session_state.get("api_url", DEFAULT_API).rstrip("/")


def get_json(endpoint):
    try:
        resp = requests.get(api_url() + endpoint, timeout=5)
        return resp.json() if resp.ok else None
    except requests.RequestException:
        return None


st.session_state.setdefault("api_url", DEFAULT_API)
st.session_state.setdefault("pred_log", [])

# ----------------------------- Sidebar -----------------------------
st.sidebar.title("Malaria Detection")
st.session_state["api_url"] = st.sidebar.text_input(
    "API URL", st.session_state["api_url"])

health = get_json("/health")
if health:
    st.sidebar.success("API online")
    st.sidebar.metric("Uptime (seconds)",
                      health.get("uptime_seconds", 0))
    st.sidebar.write("Model loaded:", health.get("model_loaded"))
else:
    st.sidebar.error("API offline - start the uvicorn server first.")

tab_pred, tab_insight, tab_train = st.tabs(
    ["Predict", "Insights", "Upload & Retrain"])

# ----------------------------- Predict -----------------------------
with tab_pred:
    st.header("Predict a single cell image")
    upload = st.file_uploader("Upload a blood-smear cell image",
                              type=["png", "jpg", "jpeg"],
                              key="pred_up")
    if upload is not None:
        st.image(upload, caption="Input image", width=250)
        if st.button("Run prediction", type="primary"):
            files = {"file": (upload.name, upload.getvalue(),
                              upload.type or "image/png")}
            try:
                resp = requests.post(api_url() + "/predict",
                                     files=files, timeout=30)
                if resp.ok:
                    data = resp.json()
                    st.metric(
                        "Prediction", data["prediction"],
                        "{:.1f}% confidence".format(
                            data["confidence"] * 100))
                    st.bar_chart(pd.DataFrame(
                        {"probability": data["probabilities"]}))
                    st.session_state["pred_log"].append(
                        data["prediction"])
                else:
                    st.error(resp.text)
            except requests.RequestException as exc:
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
    ax.set_xticklabels(CLASSES)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASSES)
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
    stats = get_json("/stats")
    uploaded = stats.get("uploaded_counts", {}) if stats else {}
    if uploaded:
        left.write("Images uploaded for retraining")
        left.bar_chart(pd.DataFrame({"uploaded": uploaded}))
    else:
        left.info("No images uploaded yet.")

    log = st.session_state["pred_log"]
    if log:
        counts = {c: log.count(c) for c in CLASSES}
        right.write("Predictions made this session")
        right.bar_chart(pd.DataFrame({"count": counts}))
    else:
        right.info("No predictions yet this session.")

# ------------------------- Upload & Retrain ------------------------
with tab_train:
    st.header("Upload data and retrain")

    st.subheader("Bulk upload")
    label = st.selectbox("Label for these images", CLASSES)
    ups = st.file_uploader("Upload multiple images",
                           type=["png", "jpg", "jpeg"],
                           accept_multiple_files=True, key="bulk_up")
    if st.button("Upload to server"):
        if not ups:
            st.warning("Choose at least one image first.")
        else:
            files = [("files", (f.name, f.getvalue(),
                                f.type or "image/png")) for f in ups]
            try:
                resp = requests.post(api_url() + "/upload",
                                     data={"label": label},
                                     files=files, timeout=120)
                if resp.ok:
                    st.success("Saved {} images as {}.".format(
                        resp.json()["saved"], label))
                else:
                    st.error(resp.text)
            except requests.RequestException as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Retrain the model")
    st.write("Fine-tunes the current model on the uploaded images.")
    epochs = st.slider("Epochs", 1, 10, 3)
    if st.button("Trigger retraining", type="primary"):
        with st.spinner("Retraining... this can take a few minutes."):
            try:
                resp = requests.post(api_url() + "/retrain",
                                     params={"epochs": epochs},
                                     timeout=1800)
                if resp.ok:
                    st.success("Retraining complete.")
                    st.json(resp.json())
                else:
                    st.error(resp.text)
            except requests.RequestException as exc:
                st.error(str(exc))
