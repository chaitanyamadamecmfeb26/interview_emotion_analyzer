"""
face_emotion/train.py
Train the CNN on FER2013 and save the model to models/.

Usage:
    python face_emotion/train.py
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from face_emotion.model import build_face_cnn
from utils.config import (FER_TRAIN_DIR, FER_TEST_DIR, FACE_MODEL_PATH,
                           IMG_SIZE, FACE_EPOCHS, FACE_BATCH, FACE_EMOTIONS, MODELS_DIR)
from utils.helpers import ensure_dir, plot_training_history, plot_confusion_matrix


def get_data_generators():
    """Return train and validation ImageDataGenerators."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        validation_split=0.1          # 10 % of train as validation
    )

    # Test / inference generator – only rescale
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        FER_TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=FACE_BATCH,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        classes=FACE_EMOTIONS
    )

    val_gen = train_datagen.flow_from_directory(
        FER_TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=FACE_BATCH,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        classes=FACE_EMOTIONS
    )

    test_gen = test_datagen.flow_from_directory(
        FER_TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=FACE_BATCH,
        class_mode="categorical",
        shuffle=False,
        classes=FACE_EMOTIONS
    )

    return train_gen, val_gen, test_gen


def train():
    ensure_dir(MODELS_DIR)

    print("=" * 60)
    print("  Face Emotion CNN – Training")
    print("=" * 60)

    train_gen, val_gen, test_gen = get_data_generators()

    print(f"\nTrain samples : {train_gen.samples}")
    print(f"Val   samples : {val_gen.samples}")
    print(f"Test  samples : {test_gen.samples}")
    print(f"Classes       : {train_gen.class_indices}\n")

    model = build_face_cnn(num_classes=len(FACE_EMOTIONS))
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        ModelCheckpoint(FACE_MODEL_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                          min_lr=1e-6, verbose=1)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=FACE_EPOCHS,
        callbacks=callbacks
    )

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print("\nEvaluating on test set …")
    loss, acc = model.evaluate(test_gen)
    print(f"Test accuracy : {acc:.4f}   Test loss : {loss:.4f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_history(history, "Face Emotion CNN Training",
                          save_path=os.path.join(MODELS_DIR, "face_training_curve.png"))

    # Confusion matrix
    test_gen.reset()
    y_pred = np.argmax(model.predict(test_gen), axis=1)
    y_true = test_gen.classes
    plot_confusion_matrix(y_true, y_pred, FACE_EMOTIONS,
                          "Face Emotion - Confusion Matrix",
                          save_path=os.path.join(MODELS_DIR, "face_confusion_matrix.png"))

    print(f"\nModel saved -> {FACE_MODEL_PATH}")


if __name__ == "__main__":
    train()
