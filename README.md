# 🎯 AI-Powered Interview Emotion Analyzer

A multimodal deep learning project combining **CNN (face)** + **LSTM (voice)** + **Confidence scoring**.

---

## 📂 Step 1 — Place Datasets

Unzip the four datasets **directly into the `dataset/` folder** so it looks like this:

```
interview_emotion_analyzer/
└── dataset/
    ├── FER2013/
    │   ├── train/
    │   │   ├── angry/
    │   │   ├── disgust/
    │   │   ├── fear/
    │   │   ├── happy/
    │   │   ├── neutral/
    │   │   ├── sad/
    │   │   └── surprise/
    │   └── test/
    │       └── (same 7 folders)
    │
    ├── RAVDESS/
    │   ├── Actor_01/
    │   ├── Actor_02/
    │   └── ... Actor_24/
    │
    ├── CREMAD/
    │   └── AudioWAV/
    │       └── *.wav files
    │
    └── TESS/
        ├── OAF_angry/
        ├── OAF_disgust/
        ├── OAF_Fear/
        ├── OAF_happy/
        ├── OAF_neutral/
        ├── OAF_Pleasant_surprise/
        ├── OAF_Sad/
        └── TESS Toronto emotional speech set data/
            └── (YAF_* folders)
```

> **How to unzip:**
> - Windows: Right-click each ZIP → "Extract Here" → move the extracted folder into `dataset/`
> - Linux/Mac: `unzip FER2013.zip -d dataset/`

---

## ⚙️ Step 2 — Install Requirements

```bash
pip install -r requirements.txt
```

---

## 🏋️ Step 3 — Train the Models

### Face Emotion CNN (FER2013)
```bash
python face_emotion/train.py
```
- Reads from `dataset/FER2013/train/` and `test/`
- Saves → `models/face_emotion_cnn.h5`
- Time: ~20–40 min CPU / ~5 min GPU

### Voice Emotion LSTM (RAVDESS + CREMA-D + TESS)
```bash
python voice_emotion/train.py
```
- Reads all three audio datasets automatically
- Saves → `models/voice_emotion_lstm.h5` + `models/voice_scaler.pkl`
- Time: ~15–20 min CPU

---

## ▶️ Step 4 — Run the Project

### Option A: Real-time OpenCV window (webcam + optional mic)
```bash
python main.py
```
Press `q` to quit. A final session report prints in the terminal.

### Option B: Streamlit web dashboard
```bash
streamlit run app/dashboard.py
```
### Option C: Google Colab (with GPU acceleration)
If you don't have a local GPU or want to run training/inference in the cloud:
1. Open Google Colab: [colab.research.google.com](https://colab.research.google.com/)
2. Click **Upload** and upload the [interview_emotion_analyzer_colab.ipynb](file:///c:/Users/PGCP-AI/Desktop/interview_emotion_analyzer/interview_emotion_analyzer_colab.ipynb) notebook from the project root.
3. Follow the notebook steps to mount Google Drive or upload the project ZIP, install dependencies, train models, and run the Streamlit dashboard via localtunnel.

---

## 🧠 Architecture Summary

### Face CNN
```
Input 48×48 grayscale
  → Conv2D(32) + BN + ReLU + MaxPool + Dropout
  → Conv2D(64) + BN + ReLU + MaxPool + Dropout
  → Conv2D(128)+ BN + ReLU + MaxPool + Dropout
  → Dense(256) + Dropout
  → Softmax(7 emotions)
```

### Voice LSTM
```
MFCC(40) + Chroma(12) + SpectralContrast(7) = 59 features × 174 time steps
  → LSTM(128, return_sequences=True)
  → LSTM(64)
  → Dense(64, relu)
  → Softmax(7 emotions)
```

### Confidence Formula
```
Score = 0.4 × Voice Stability
      + 0.3 × Eye Contact
      + 0.3 × Speech Fluency
```

---

## 📊 Datasets Used

| Dataset  | Type  | Emotions | Approx. Size |
|----------|-------|----------|-------------|
| FER2013  | Images | 7 | ~35,000 face images |
| RAVDESS  | Audio  | 8 | 1,440 clips, 24 actors |
| CREMA-D  | Audio  | 6 | 7,442 clips, 91 actors |
| TESS     | Audio  | 7 | 2,800 clips |

---

## 📁 Full Project Structure

```
interview_emotion_analyzer/
│
├── dataset/                    ← PUT EXTRACTED DATASETS HERE
├── models/                     ← Trained models saved here automatically
│
├── face_emotion/
│   ├── model.py                ← CNN definition
│   ├── train.py                ← Training script
│   └── predict.py              ← Inference + OpenCV annotation
│
├── voice_emotion/
│   ├── features.py             ← MFCC/Chroma/Spectral extraction
│   ├── model.py                ← LSTM definition
│   ├── train.py                ← Training script
│   └── predict.py              ← Inference from WAV
│
├── confidence_analysis/
│   └── confidence.py           ← Score formula + report
│
├── app/
│   └── dashboard.py            ← Streamlit UI
│
├── notebooks/
│   └── walkthrough.ipynb       ← Step-by-step for presentation
│
├── utils/
│   ├── config.py               ← All paths and settings
│   └── helpers.py              ← Plot utilities
│
├── main.py                     ← Real-time demo entry point
└── requirements.txt
```
