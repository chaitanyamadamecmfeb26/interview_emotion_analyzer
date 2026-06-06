"""
voice_emotion/predict.py
Load trained LSTM and run inference on a WAV file or a raw numpy array.
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
import joblib

from voice_emotion.features import extract_features
from utils.config import VOICE_MODEL_PATH, VOICE_EMOTIONS, MODELS_DIR

SCALER_PATH = os.path.join(MODELS_DIR, "voice_scaler.pkl")


class VoiceEmotionPredictor:
    """Predict emotion from a WAV file path or a numpy audio array."""

    def __init__(self,
                 model_path: str = VOICE_MODEL_PATH,
                 scaler_path: str = SCALER_PATH):
        for p in (model_path, scaler_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Voice model artefact not found: {p}\n"
                    "Run  python voice_emotion/train.py  first."
                )
        self.model  = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

    def _normalise(self, feat: np.ndarray) -> np.ndarray:
        """Apply the fitted scaler to a single feature array (F, T)."""
        F, T = feat.shape
        feat_flat = feat.reshape(1, F * T)
        return self.scaler.transform(feat_flat).reshape(1, F, T).astype(np.float32)

    def predict_file(self, wav_path: str) -> dict:
        """
        Predict the emotion of a WAV file.

        Returns
        -------
        dict with keys: emotion, confidence, probabilities
        """
        feat = extract_features(wav_path)
        if feat is None:
            return {"emotion": "unknown", "confidence": 0.0, "probabilities": {}}
        return self._predict_features(feat)

    def _predict_features(self, feat: np.ndarray) -> dict:
        inp   = self._normalise(feat)
        probs = self.model.predict(inp, verbose=0)[0]
        idx   = int(np.argmax(probs))
        return {
            "emotion":       VOICE_EMOTIONS[idx],
            "confidence":    float(probs[idx]),
            "probabilities": {e: float(p) for e, p in zip(VOICE_EMOTIONS, probs)}
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python voice_emotion/predict.py path/to/audio.wav")
        sys.exit(1)
    predictor = VoiceEmotionPredictor()
    result = predictor.predict_file(sys.argv[1])
    print(f"\nPredicted emotion : {result['emotion']} ({result['confidence']*100:.1f}%)")
    print("All probabilities :")
    for e, p in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(p * 30)
        print(f"  {e:10s} {p*100:5.1f}%  {bar}")
