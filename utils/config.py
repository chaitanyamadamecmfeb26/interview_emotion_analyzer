"""
utils/config.py
Central configuration for paths, labels, and hyperparameters.
"""

import os

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR  = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")

# ── Face emotion ──────────────────────────────────────────────────────────────
FER_DIR        = os.path.join(DATASET_DIR, "FER2013")
FER_TRAIN_DIR  = os.path.join(FER_DIR, "train")
FER_TEST_DIR   = os.path.join(FER_DIR, "test")
FACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_emotion_cnn.h5")

FACE_EMOTIONS  = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE       = 48          # FER2013 images are 48×48 grayscale
FACE_EPOCHS    = 30
FACE_BATCH     = 64

# ── Voice emotion ─────────────────────────────────────────────────────────────
RAVDESS_DIR  = os.path.join(DATASET_DIR, "RAVDESS")
CREMAD_DIR   = os.path.join(DATASET_DIR, "CREMAD", "AudioWAV")
TESS_DIR     = os.path.join(DATASET_DIR, "TESS")
VOICE_MODEL_PATH = os.path.join(MODELS_DIR, "voice_emotion_lstm.h5")

VOICE_EMOTIONS  = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
N_MFCC          = 40
MAX_PAD_LEN     = 174        # ~4 s of audio at 22 kHz
VOICE_EPOCHS    = 50
VOICE_BATCH     = 32

# ── Confidence weights ────────────────────────────────────────────────────────
W_VOICE_STABILITY = 0.4
W_EYE_CONTACT     = 0.3
W_SPEECH_FLUENCY  = 0.3
