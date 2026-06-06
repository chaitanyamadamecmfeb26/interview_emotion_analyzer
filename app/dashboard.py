"""
app/dashboard.py
Streamlit dashboard for the Interview Emotion Analyzer.

Run:
    streamlit run app/dashboard.py

Modes:
  1. Live Demo    – webcam + microphone (requires trained models)
  2. Image Demo   – upload a photo for face emotion analysis
  3. Audio Demo   – upload a WAV file for voice emotion analysis
"""

import os, sys, tempfile, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from utils.config import FACE_EMOTIONS, VOICE_EMOTIONS, FACE_MODEL_PATH, VOICE_MODEL_PATH

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Interview Emotion Analyzer",
    page_icon="🎯",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    border: 1px solid #0f3460;
    color: white;
}
.metric-value { font-size: 2.5rem; font-weight: bold; color: #e94560; }
.metric-label { font-size: 0.9rem; color: #a8a8b3; margin-top: 4px; }
.emotion-bar {
    height: 8px;
    border-radius: 4px;
    background: #e94560;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Controls")
mode = st.sidebar.radio(
    "Select Mode",
    ["📷 Image Demo", "🎵 Audio Demo", "📹 Webcam Demo (Live)"]
)

st.title("🎯 AI-Powered Interview Emotion Analyzer")
st.markdown("*Multimodal emotion and confidence analysis using CNN + LSTM*")
st.divider()


# ── Helper: draw emotion bar chart ────────────────────────────────────────────
def emotion_bar_chart(probs: dict, title: str):
    emotions = list(probs.keys())
    values   = [probs[e] * 100 for e in emotions]
    colors   = ["#e94560" if v == max(values) else "#0f3460" for v in values]

    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    bars = ax.barh(emotions, values, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", color="white")
    ax.set_title(title, color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1 – Image Demo
# ─────────────────────────────────────────────────────────────────────────────
if mode == "📷 Image Demo":
    st.header("📷 Facial Emotion Detection")
    st.info("Upload a face photo to predict the emotion using the trained CNN.")

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        img_bgr = cv2.imread(tmp_path)
        os.unlink(tmp_path)

        if img_bgr is None:
            st.error("Could not read image.")
        else:
            col1, col2 = st.columns([1, 1])

            with col1:
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                         caption="Uploaded Image", use_column_width=True)

            with col2:
                # ── Check if model exists ─────────────────────────────────────
                if not os.path.exists(FACE_MODEL_PATH):
                    st.warning(
                        "⚠️ Face model not found.\n\n"
                        "Train it first:\n```\npython face_emotion/train.py\n```"
                    )
                else:
                    from face_emotion.predict import FaceEmotionPredictor
                    predictor = FaceEmotionPredictor()
                    annotated, results = predictor.annotate_frame(img_bgr)

                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                             caption="Detected Emotions", use_column_width=True)

                    if results:
                        r = results[0]
                        st.markdown(f"### Emotion: **{r['emotion'].upper()}**")
                        st.markdown(f"Confidence: `{r['confidence']*100:.1f}%`")
                        st.pyplot(emotion_bar_chart(r["probabilities"], "Emotion Probabilities"))
                    else:
                        st.warning("No face detected. Try a clearer frontal photo.")


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2 – Audio Demo
# ─────────────────────────────────────────────────────────────────────────────
elif mode == "🎵 Audio Demo":
    st.header("🎵 Voice Emotion Recognition")
    st.info("Upload a WAV file to predict the voice emotion using the trained LSTM.")

    uploaded = st.file_uploader("Upload a WAV file", type=["wav"])

    if uploaded:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.audio(tmp_path, format="audio/wav")

        if not os.path.exists(VOICE_MODEL_PATH):
            st.warning(
                "⚠️ Voice model not found.\n\n"
                "Train it first:\n```\npython voice_emotion/train.py\n```"
            )
        else:
            from voice_emotion.predict import VoiceEmotionPredictor

            with st.spinner("Extracting features and predicting …"):
                predictor = VoiceEmotionPredictor()
                result = predictor.predict_file(tmp_path)

            os.unlink(tmp_path)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"### Emotion: **{result['emotion'].upper()}**")
                st.markdown(f"Confidence: `{result['confidence']*100:.1f}%`")
            with col2:
                if result.get("probabilities"):
                    st.pyplot(emotion_bar_chart(result["probabilities"],
                                                "Voice Emotion Probabilities"))

        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ─────────────────────────────────────────────────────────────────────────────
# MODE 3 – Webcam Live Demo
# ─────────────────────────────────────────────────────────────────────────────
else:
    st.header("📹 Live Webcam Demo")
    st.info(
        "This mode runs the face emotion CNN in real-time on your webcam.\n\n"
        "**Requirements:** trained models + webcam access in browser.\n\n"
        "For full live experience, run the standalone script:\n"
        "```\npython main.py\n```"
    )

    if not os.path.exists(FACE_MODEL_PATH):
        st.warning(
            "⚠️ Face model not found. Train it first:\n"
            "```\npython face_emotion/train.py\n```"
        )
    else:
        from face_emotion.predict import FaceEmotionPredictor

        run = st.toggle("▶ Start Webcam")
        FRAME_WINDOW = st.image([])
        emotion_display = st.empty()

        if run:
            predictor = FaceEmotionPredictor()
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot open webcam.")
            else:
                frame_count = 0
                while run:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to read frame.")
                        break
                    annotated, results = predictor.annotate_frame(frame)
                    FRAME_WINDOW.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB", use_column_width=True
                    )
                    if results:
                        r = results[0]
                        emotion_display.markdown(
                            f"**Detected:** `{r['emotion'].upper()}`  "
                            f"({r['confidence']*100:.0f}%)"
                        )
                    frame_count += 1
                    time.sleep(0.03)   # ~30 fps cap
                cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:#a8a8b3; font-size:0.8rem;'>"
    "AI-Powered Interview Emotion Analyzer · CNN + LSTM · FER2013 + RAVDESS + CREMA-D + TESS"
    "</center>",
    unsafe_allow_html=True
)
