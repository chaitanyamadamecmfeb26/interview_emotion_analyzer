"""
voice_emotion/train.py
Train the LSTM on RAVDESS + CREMA-D + TESS and save the model.

Usage:
    python voice_emotion/train.py
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from voice_emotion.features import load_all_voice_data
from voice_emotion.model import build_voice_lstm
from utils.config import (VOICE_MODEL_PATH, VOICE_EMOTIONS,
                           VOICE_EPOCHS, VOICE_BATCH, MODELS_DIR)
from utils.helpers import ensure_dir, plot_training_history, plot_confusion_matrix


def normalise(X_train, X_val, X_test):
    """Per-feature z-score normalisation (fit on train only)."""
    N_tr, F, T = X_train.shape
    # Flatten to (N, F*T) for scaler, then reshape back
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train.reshape(N_tr, -1)).reshape(N_tr, F, T)
    X_v  = scaler.transform(X_val.reshape(X_val.shape[0], -1)).reshape(X_val.shape)
    X_te = scaler.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape)
    return X_tr, X_v, X_te, scaler


def train():
    ensure_dir(MODELS_DIR)

    print("=" * 60)
    print("  Voice Emotion LSTM – Training")
    print("=" * 60)

    X, y = load_all_voice_data()

    # Train / val / test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15,
                                                         stratify=y, random_state=42)
    X_train, X_val, y_train, y_val   = train_test_split(X_train, y_train, test_size=0.15,
                                                         stratify=y_train, random_state=42)

    X_train, X_val, X_test, scaler = normalise(X_train, X_val, X_test)

    # Save scaler for inference
    import joblib
    scaler_path = os.path.join(MODELS_DIR, "voice_scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved -> {scaler_path}")

    n_features, time_steps = X_train.shape[1], X_train.shape[2]
    num_classes = len(VOICE_EMOTIONS)

    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat   = to_categorical(y_val,   num_classes)

    print(f"\nTrain : {X_train.shape}   Val : {X_val.shape}   Test : {X_test.shape}")

    model = build_voice_lstm(num_classes, n_features, time_steps)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        ModelCheckpoint(VOICE_MODEL_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, min_lr=1e-6, verbose=1)
    ]

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=VOICE_EPOCHS,
        batch_size=VOICE_BATCH,
        callbacks=callbacks
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\nEvaluating on test set …")
    y_test_cat = to_categorical(y_test, num_classes)
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test accuracy : {acc:.4f}   Test loss : {loss:.4f}")

    plot_training_history(history, "Voice Emotion LSTM Training",
                          save_path=os.path.join(MODELS_DIR, "voice_training_curve.png"))

    y_pred = np.argmax(model.predict(X_test), axis=1)
    plot_confusion_matrix(y_test, y_pred, VOICE_EMOTIONS,
                          "Voice Emotion - Confusion Matrix",
                          save_path=os.path.join(MODELS_DIR, "voice_confusion_matrix.png"))

    print(f"\nModel saved -> {VOICE_MODEL_PATH}")


if __name__ == "__main__":
    train()
