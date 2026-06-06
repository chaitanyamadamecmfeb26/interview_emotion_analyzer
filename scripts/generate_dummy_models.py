"""
scripts/generate_dummy_models.py
Generates and saves dummy (untrained/initialized) Keras models and a scaler
so the real-time analyzer and dashboard can run immediately.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import joblib

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from utils.config import (FACE_MODEL_PATH, VOICE_MODEL_PATH, MODELS_DIR,
                           FACE_EMOTIONS, VOICE_EMOTIONS)
from face_emotion.model import build_face_cnn
from voice_emotion.model import build_voice_lstm
from utils.helpers import ensure_dir

def main():
    print("Creating models directory...")
    ensure_dir(MODELS_DIR)

    # 1. Build and save Face CNN
    print("Building Face CNN...")
    face_model = build_face_cnn(num_classes=len(FACE_EMOTIONS))
    face_model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"Saving Face CNN to {FACE_MODEL_PATH}...")
    face_model.save(FACE_MODEL_PATH)

    # 2. Build and save Voice LSTM
    print("Building Voice LSTM...")
    voice_model = build_voice_lstm(num_classes=len(VOICE_EMOTIONS))
    voice_model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"Saving Voice LSTM to {VOICE_MODEL_PATH}...")
    voice_model.save(VOICE_MODEL_PATH)

    # 3. Create and save Voice Scaler
    print("Fitting dummy Voice Scaler...")
    # 59 features * 174 time steps = 10266 input size
    dummy_data = np.random.randn(10, 59 * 174)
    scaler = StandardScaler()
    scaler.fit(dummy_data)
    
    scaler_path = os.path.join(MODELS_DIR, "voice_scaler.pkl")
    print(f"Saving Voice Scaler to {scaler_path}...")
    joblib.dump(scaler, scaler_path)

    print("\n[SUCCESS] Dummy models and scaler generated successfully!")

if __name__ == "__main__":
    main()
