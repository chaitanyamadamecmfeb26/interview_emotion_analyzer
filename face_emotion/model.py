"""
face_emotion/model.py
Simple CNN architecture for FER2013 facial emotion recognition.

Architecture (easy to follow):
  Input (48×48 grayscale)
  → Conv2D(32) + BN + ReLU + MaxPool + Dropout
  → Conv2D(64) + BN + ReLU + MaxPool + Dropout
  → Conv2D(128)+ BN + ReLU + MaxPool + Dropout
  → Flatten → Dense(256) + Dropout → Dense(7, softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_face_cnn(num_classes: int = 7, input_shape: tuple = (48, 48, 1)) -> tf.keras.Model:
    """
    Build and return the face emotion CNN.

    Parameters
    ----------
    num_classes  : number of emotion categories (default 7 for FER2013)
    input_shape  : (H, W, C) – grayscale so C=1
    """
    model = models.Sequential(name="FaceEmotionCNN")

    # ── Block 1 ──────────────────────────────────────────────────────────────
    model.add(layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape,
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.25))

    # ── Block 2 ──────────────────────────────────────────────────────────────
    model.add(layers.Conv2D(64, (3, 3), padding="same",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.25))

    # ── Block 3 ──────────────────────────────────────────────────────────────
    model.add(layers.Conv2D(128, (3, 3), padding="same",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.25))

    # ── Classifier head ───────────────────────────────────────────────────────
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


if __name__ == "__main__":
    m = build_face_cnn()
    m.summary()
