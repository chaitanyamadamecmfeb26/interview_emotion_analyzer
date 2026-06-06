"""
voice_emotion/features.py
Extract MFCC + Chroma + Spectral Contrast features from .wav files.
Handles RAVDESS, CREMA-D, and TESS label conventions.
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

from utils.config import (RAVDESS_DIR, CREMAD_DIR, TESS_DIR,
                           VOICE_EMOTIONS, N_MFCC, MAX_PAD_LEN)


# ── Label parsers ─────────────────────────────────────────────────────────────

RAVDESS_EMOTION_MAP = {
    "01": "neutral",  "02": "neutral",  "03": "happy",
    "04": "sad",      "05": "angry",    "06": "fear",
    "07": "disgust",  "08": "surprise"
}

CREMAD_EMOTION_MAP = {
    "ANG": "angry",   "DIS": "disgust",  "FEA": "fear",
    "HAP": "happy",   "NEU": "neutral",  "SAD": "sad"
}

# TESS folder names contain the emotion directly (e.g. OAF_angry)
TESS_FOLDER_MAP = {
    "angry": "angry",   "disgust": "disgust",  "fear": "fear",
    "happy": "happy",   "neutral": "neutral",  "sad": "sad",
    "surprise": "surprise", "pleasant_surprise": "surprise"
}


def _label_from_ravdess(filename: str):
    """Parse emotion from RAVDESS filename:  03-01-<emotion_code>-…"""
    parts = os.path.splitext(filename)[0].split("-")
    code = parts[2] if len(parts) > 2 else None
    return RAVDESS_EMOTION_MAP.get(code)


def _label_from_cremad(filename: str):
    """Parse emotion from CREMA-D filename: 1001_DFA_ANG_XX.wav"""
    parts = os.path.splitext(filename)[0].split("_")
    code = parts[2] if len(parts) > 2 else None
    return CREMAD_EMOTION_MAP.get(code)


def _label_from_tess_folder(folder_name: str):
    """Parse emotion from TESS folder name (case-insensitive)."""
    name = folder_name.lower()
    for key, val in TESS_FOLDER_MAP.items():
        if key in name:
            return val
    return None


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(wav_path: str,
                     n_mfcc: int = N_MFCC,
                     max_pad_len: int = MAX_PAD_LEN) -> np.ndarray | None:
    """
    Extract a fixed-length feature vector from a WAV file.

    Features (all flattened and concatenated):
      • MFCC (n_mfcc × T)
      • Chroma  (12 × T)
      • Spectral Contrast (7 × T)

    All are padded/truncated to max_pad_len time steps,
    resulting in a 2-D array of shape (n_features, max_pad_len).
    """
    try:
        y, sr = librosa.load(wav_path, sr=22050, mono=True)

        mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        chroma      = librosa.feature.chroma_stft(y=y, sr=sr)
        spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

        def pad(feat):
            if feat.shape[1] < max_pad_len:
                return np.pad(feat, ((0, 0), (0, max_pad_len - feat.shape[1])))
            return feat[:, :max_pad_len]

        feat = np.vstack([pad(mfcc), pad(chroma), pad(spec_contrast)])  # (59, 174)
        return feat.astype(np.float32)

    except Exception as e:
        print(f"  [WARN] Skipping {wav_path}: {e}")
        return None


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_ravdess(base_dir: str = RAVDESS_DIR):
    X, y = [], []
    for actor in sorted(os.listdir(base_dir)):
        actor_path = os.path.join(base_dir, actor)
        if not os.path.isdir(actor_path):
            continue
        for fname in os.listdir(actor_path):
            if not fname.endswith(".wav"):
                continue
            label = _label_from_ravdess(fname)
            if label not in VOICE_EMOTIONS:
                continue
            feat = extract_features(os.path.join(actor_path, fname))
            if feat is not None:
                X.append(feat)
                y.append(VOICE_EMOTIONS.index(label))
    return X, y


def load_cremad(base_dir: str = CREMAD_DIR):
    X, y = [], []
    for fname in sorted(os.listdir(base_dir)):
        if not fname.endswith(".wav"):
            continue
        label = _label_from_cremad(fname)
        if label not in VOICE_EMOTIONS:
            continue
        feat = extract_features(os.path.join(base_dir, fname))
        if feat is not None:
            X.append(feat)
            y.append(VOICE_EMOTIONS.index(label))
    return X, y


def load_tess(base_dir: str = TESS_DIR):
    X, y = [], []
    for root, dirs, files in os.walk(base_dir):
        folder = os.path.basename(root)
        label = _label_from_tess_folder(folder)
        if label not in VOICE_EMOTIONS:
            continue
        for fname in files:
            if not fname.endswith(".wav"):
                continue
            feat = extract_features(os.path.join(root, fname))
            if feat is not None:
                X.append(feat)
                y.append(VOICE_EMOTIONS.index(label))
    return X, y


def load_all_voice_data():
    """Load RAVDESS + CREMA-D + TESS and return (X, y) arrays."""
    print("Loading RAVDESS ...")
    Xr, yr = load_ravdess()
    print(f"  -> {len(Xr)} samples")

    print("Loading CREMA-D ...")
    Xc, yc = load_cremad()
    print(f"  -> {len(Xc)} samples")

    print("Loading TESS ...")
    Xt, yt = load_tess()
    print(f"  -> {len(Xt)} samples")

    X = np.array(Xr + Xc + Xt, dtype=np.float32)   # (N, 59, 174)
    y = np.array(yr + yc + yt, dtype=np.int32)
    print(f"\nTotal voice samples : {len(X)}")
    return X, y


if __name__ == "__main__":
    X, y = load_all_voice_data()
    print("X shape:", X.shape)
    print("y distribution:", {VOICE_EMOTIONS[i]: int((y == i).sum()) for i in range(len(VOICE_EMOTIONS))})
