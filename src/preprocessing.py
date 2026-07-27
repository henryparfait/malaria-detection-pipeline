"""Image preprocessing utilities shared by prediction and retraining.

Mirrors exactly what the training notebook did so the API and the
notebook produce identical predictions.
"""
import json
import os

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")


def load_metadata(path=METADATA_PATH):
    """Read the metadata.json saved alongside the model."""
    with open(path) as handle:
        return json.load(handle)


_META = load_metadata()
IMG_SIZE = _META["img_size"]
CLASS_NAMES = _META["class_names"]
THRESHOLD = _META.get("threshold", 0.5)


def _preprocess_tensor(img):
    """Resize to the model input size and apply MobileNetV2 scaling."""
    img = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img)
    return tf.expand_dims(img, 0)


def preprocess_bytes(image_bytes):
    """Decode raw image bytes into a (1, H, W, 3) preprocessed batch."""
    img = tf.io.decode_image(image_bytes, channels=3,
                             expand_animations=False)
    return _preprocess_tensor(img)


def preprocess_path(path):
    """Read an image file from disk into a preprocessed batch."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    return _preprocess_tensor(img)
