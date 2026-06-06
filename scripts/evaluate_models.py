"""
scripts/evaluate_models.py
Evaluate pre-trained Face and Voice emotion models, print classification reports,
and generate confusion matrix visualizations.

Usage:
    python scripts/evaluate_models.py
"""

import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import joblib

# Add project root to python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from utils.config import (
    FER_TEST_DIR, FACE_MODEL_PATH, FACE_EMOTIONS, IMG_SIZE, FACE_BATCH,
    VOICE_MODEL_PATH, VOICE_EMOTIONS, MODELS_DIR
)
from utils.helpers import ensure_dir, plot_confusion_matrix
from voice_emotion.features import load_all_voice_data

def evaluate_face_model():
    print("\n" + "=" * 60)
    print("  Evaluating Face Emotion CNN Model")
    print("=" * 60)
    
    if not os.path.exists(FACE_MODEL_PATH):
        print(f"[ERROR] Face model not found at {FACE_MODEL_PATH}")
        print("Please train it first using: python face_emotion/train.py")
        return

    print("Loading test data...")
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        FER_TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=FACE_BATCH,
        class_mode="categorical",
        shuffle=False,
        classes=FACE_EMOTIONS
    )
    
    print("Loading Face CNN model...")
    model = tf.keras.models.load_model(FACE_MODEL_PATH)
    
    print("Running predictions...")
    test_gen.reset()
    predictions = model.predict(test_gen)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes
    
    save_path = os.path.join(MODELS_DIR, "face_confusion_matrix.png")
    print(f"Generating confusion matrix and classification report...")
    plot_confusion_matrix(
        y_true, y_pred, FACE_EMOTIONS,
        "Face Emotion - Confusion Matrix",
        save_path=save_path
    )
    print(f"[SUCCESS] Face Confusion Matrix saved to -> {save_path}")

def evaluate_voice_model():
    print("\n" + "=" * 60)
    print("  Evaluating Voice Emotion LSTM Model")
    print("=" * 60)
    
    if not os.path.exists(VOICE_MODEL_PATH):
        print(f"[ERROR] Voice model not found at {VOICE_MODEL_PATH}")
        print("Please train it first using: python voice_emotion/train.py")
        return
        
    scaler_path = os.path.join(MODELS_DIR, "voice_scaler.pkl")
    if not os.path.exists(scaler_path):
        print(f"[ERROR] Voice scaler not found at {scaler_path}")
        return

    print("Loading and extracting features from voice dataset...")
    X, y = load_all_voice_data()
    
    # Train / val / test split using identical random state/split ratio as train.py
    print("Splitting data into train/val/test splits...")
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    
    print("Loading voice scaler and normalising features...")
    scaler = joblib.load(scaler_path)
    N_te, F, T = X_test.shape
    X_test_scaled = scaler.transform(X_test.reshape(N_te, -1)).reshape(N_te, F, T)
    
    print("Loading Voice LSTM model...")
    model = tf.keras.models.load_model(VOICE_MODEL_PATH)
    
    print("Running predictions...")
    predictions = model.predict(X_test_scaled)
    y_pred = np.argmax(predictions, axis=1)
    
    save_path = os.path.join(MODELS_DIR, "voice_confusion_matrix.png")
    print(f"Generating confusion matrix and classification report...")
    plot_confusion_matrix(
        y_test, y_pred, VOICE_EMOTIONS,
        "Voice Emotion - Confusion Matrix",
        save_path=save_path
    )
    print(f"[SUCCESS] Voice Confusion Matrix saved to -> {save_path}")

def main():
    ensure_dir(MODELS_DIR)
    evaluate_face_model()
    evaluate_voice_model()

if __name__ == "__main__":
    main()
