"""Retrain the existing model on uploaded data.

Loads the previously trained model as a pre-trained base and
continues training (fine-tuning) on whatever images have been
uploaded into data/train/<class>/.
"""
import os
import sys

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as model_mod  # noqa: E402
from preprocessing import CLASS_NAMES, IMG_SIZE  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")


def class_counts():
    """Count uploaded images available per class."""
    counts = {}
    for name in CLASS_NAMES:
        folder = os.path.join(TRAIN_DIR, name)
        if os.path.isdir(folder):
            counts[name] = len(os.listdir(folder))
        else:
            counts[name] = 0
    return counts


def _build_dataset(batch_size):
    ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size, label_mode="binary",
        class_names=CLASS_NAMES)
    ds = ds.map(lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y))
    return ds.prefetch(tf.data.AUTOTUNE)


def retrain(epochs=3, batch_size=16):
    """Fine-tune the saved model on uploaded data and save it back."""
    counts = class_counts()
    ready = sum(1 for value in counts.values() if value > 0)
    if ready < 2:
        raise ValueError(
            "Upload images for both classes before retraining. "
            "Current counts: {}".format(counts))

    dataset = _build_dataset(batch_size)
    net = model_mod.load_model()
    net.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")])

    history = net.fit(dataset, epochs=epochs, verbose=1)
    model_mod.save_model(net)

    final = {key: round(float(value[-1]), 4)
             for key, value in history.history.items()}
    return {"epochs": epochs, "trained_on": counts, "metrics": final}


if __name__ == "__main__":
    print(retrain())
