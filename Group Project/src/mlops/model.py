"""PAD model: the lightweight depthwise-separable CNN from Group Task 2 (`model.py`), small enough
for the Raspberry Pi 3 CPU. Output: live score in [0, 1]."""

import csv
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf  # noqa: E402


def build_model(img_size, learning_rate):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(img_size, img_size, 3)),
        tf.keras.layers.Conv2D(16, 3, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(momentum=0.9),
        tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.SeparableConv2D(32, 3, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(momentum=0.9),
        tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.SeparableConv2D(64, 3, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(momentum=0.9),
        tf.keras.layers.ReLU(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid", name="live_score"),
    ], name="pad_cnn64")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model


def load_model(path):
    return tf.keras.models.load_model(path)


def predict(model, images):
    """Live scores for uint8 images (N, H, W, 3)."""
    if len(images) == 0:
        return np.zeros(0, np.float32)
    return model.predict(images.astype(np.float32) / 255.0, batch_size=256, verbose=0).ravel()


def load_set(art_data, name):
    x = np.load(art_data / f"X_{name}.npy")
    y = np.load(art_data / f"y_{name}.npy").astype(np.float32)
    with open(art_data / f"meta_{name}.csv", newline="", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    return x, y, meta
