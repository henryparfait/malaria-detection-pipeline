"""Single-image prediction logic used by the API."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as model_mod  # noqa: E402
from preprocessing import (  # noqa: E402
    CLASS_NAMES,
    THRESHOLD,
    preprocess_bytes,
    preprocess_path,
)

_model = None


def get_model():
    """Lazily load and cache the model (reload after retraining)."""
    global _model
    if _model is None:
        _model = model_mod.load_model()
    return _model


def _format(prob):
    """Turn a sigmoid probability into a labelled result dict."""
    idx = int(prob >= THRESHOLD)
    conf = prob if idx == 1 else 1.0 - prob
    return {
        "prediction": CLASS_NAMES[idx],
        "confidence": round(conf, 4),
        "probabilities": {
            CLASS_NAMES[0]: round(1.0 - prob, 4),
            CLASS_NAMES[1]: round(prob, 4),
        },
    }


def predict_bytes(image_bytes):
    """Predict the class of a single image given its raw bytes."""
    batch = preprocess_bytes(image_bytes)
    prob = float(get_model().predict(batch, verbose=0).ravel()[0])
    return _format(prob)


def predict_path(path):
    """Predict the class of a single image given a file path."""
    batch = preprocess_path(path)
    prob = float(get_model().predict(batch, verbose=0).ravel()[0])
    return _format(prob)
