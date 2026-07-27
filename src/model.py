"""Model architecture and (de)serialization helpers."""
import os
import sys

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import IMG_SIZE, MODELS_DIR  # noqa: E402

MODEL_PATH = os.path.join(MODELS_DIR, "malaria_model.keras")


def build_model():
    """Recreate the MobileNetV2 transfer-learning architecture."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)


def load_model(path=MODEL_PATH):
    """Load the trained model from disk."""
    return tf.keras.models.load_model(path)


def save_model(model, path=MODEL_PATH):
    """Persist the model to disk."""
    model.save(path)
