"""
main.py
Standalone real-time Interview Emotion Analyzer.

Runs webcam face emotion detection in a OpenCV window.
Prints voice emotion predictions every 3 seconds (if PyAudio is available).

Usage:
    python main.py
"""

import os, sys, time, threading, queue
import cv2
import numpy as np

from utils.config import FACE_MODEL_PATH, VOICE_MODEL_PATH
from confidence_analysis.confidence import compute_confidence, overall_recommendation

# ── Face predictor ────────────────────────────────────────────────────────────
if not os.path.exists(FACE_MODEL_PATH):
    print(f"[ERROR] Face model not found: {FACE_MODEL_PATH}")
    print("  Run:  python face_emotion/train.py")
    sys.exit(1)

from face_emotion.predict import FaceEmotionPredictor
face_pred = FaceEmotionPredictor()

# ── Voice predictor (optional) ────────────────────────────────────────────────
VOICE_AVAILABLE = os.path.exists(VOICE_MODEL_PATH)
voice_pred = None
if VOICE_AVAILABLE:
    from voice_emotion.predict import VoiceEmotionPredictor
    voice_pred = VoiceEmotionPredictor()
    print("[INFO] Voice model loaded.")
else:
    print(f"[WARN] Voice model not found: {VOICE_MODEL_PATH}")
    print("  Run:  python voice_emotion/train.py   (voice analysis will be disabled)")


# ── Session accumulators ──────────────────────────────────────────────────────
face_history  = []   # list of prediction dicts
voice_history = []   # list of prediction dicts
voice_result  = {"emotion": "—", "confidence": 0.0}


# ── PyAudio recording thread (optional) ──────────────────────────────────────
def audio_recording_loop(result_queue: queue.Queue, stop_event: threading.Event,
                          segment_duration: float = 3.0, sr: int = 22050):
    """Record audio in segments and predict emotion."""
    try:
        import pyaudio
        import soundfile as sf
        import tempfile

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=sr,
                         input=True, frames_per_buffer=1024)
        print("[INFO] Microphone recording started.")

        while not stop_event.is_set():
            frames = []
            for _ in range(int(sr / 1024 * segment_duration)):
                if stop_event.is_set():
                    break
                frames.append(stream.read(1024, exception_on_overflow=False))

            audio_data = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32)
            audio_data /= 32768.0   # normalise to [-1, 1]

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio_data, sr)
                result = voice_pred.predict_file(tmp.name)
                os.unlink(tmp.name)

            result_queue.put(result)

        stream.stop_stream()
        stream.close()
        pa.terminate()

    except ImportError:
        print("[WARN] PyAudio not installed – microphone disabled.")
    except Exception as e:
        print(f"[WARN] Audio thread error: {e}")


# ── Overlay drawing helpers ───────────────────────────────────────────────────
def draw_info_panel(frame, face_res, v_res, conf_report):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 120), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    face_txt = f"Face: {face_res['emotion'].upper()} ({face_res['confidence']*100:.0f}%)" \
        if face_res else "Face: no face"
    voice_txt = f"Voice: {v_res['emotion'].upper()} ({v_res['confidence']*100:.0f}%)"
    conf_txt  = f"Confidence: {conf_report['confidence_score']}%  |  " \
                f"Stress: {conf_report['stress_level']}  |  " \
                f"Comm: {conf_report['communication']}"

    cv2.putText(frame, face_txt,  (10, h - 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 255, 100), 2)
    cv2.putText(frame, voice_txt, (10, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 200, 255), 2)
    cv2.putText(frame, conf_txt,  (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 215, 0),   2)
    return frame


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    global voice_result

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    # Audio thread
    result_queue = queue.Queue()
    stop_event   = threading.Event()
    if VOICE_AVAILABLE:
        audio_thread = threading.Thread(
            target=audio_recording_loop,
            args=(result_queue, stop_event),
            daemon=True
        )
        audio_thread.start()

    print("\n[INFO] Real-time interview analyzer running.")
    print("[INFO] Press  q  to quit and see the final report.\n")

    conf_report = {
        "confidence_score": 0,
        "stress_level": "—",
        "communication": "—"
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Face prediction
        annotated, face_results = face_pred.annotate_frame(frame)
        if face_results:
            face_history.append(face_results[0])
        else:
            face_history.append(None)

        # Voice prediction (non-blocking)
        if not result_queue.empty():
            voice_result = result_queue.get_nowait()
            voice_history.append(voice_result)

        # Confidence update (every 30 frames)
        if len(face_history) % 30 == 0 and face_history:
            conf_report = compute_confidence(
                voice_history or [{"emotion": "neutral", "confidence": 0.5}],
                [[r] if r is not None else [] for r in face_history[-60:]]
            )

        top_face = face_results[0] if face_results else None
        annotated = draw_info_panel(annotated, top_face, voice_result, conf_report)

        cv2.imshow("Interview Emotion Analyzer  [q=quit]", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    stop_event.set()

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  SESSION REPORT")
    print("=" * 55)

    valid_face_history = [r for r in face_history if r is not None]
    if valid_face_history:
        from collections import Counter
        face_emotions = [r["emotion"] for r in valid_face_history]
        dominant_face = Counter(face_emotions).most_common(1)[0][0]
        print(f"Dominant face emotion : {dominant_face.upper()}")
    else:
        dominant_face = "neutral"
        print("Dominant face emotion : NEUTRAL (No face detected)")

    if voice_history:
        from collections import Counter
        voice_emotions = [r["emotion"] for r in voice_history]
        dominant_voice = Counter(voice_emotions).most_common(1)[0][0]
        print(f"Dominant voice emotion: {dominant_voice.upper()}")
    else:
        dominant_voice = "neutral"

    final = compute_confidence(
        voice_history or [{"emotion": "neutral", "confidence": 0.5}],
        [[r] if r is not None else [] for r in face_history]
    ) if face_history else conf_report

    print(f"\nVoice Stability   : {final['voice_stability']}%")
    print(f"Eye Contact       : {final['eye_contact']}%")
    print(f"Speech Fluency    : {final['speech_fluency']}%")
    print(f"\nConfidence Score  : {final['confidence_score']}%")
    print(f"Stress Level      : {final['stress_level']}")
    print(f"Communication     : {final['communication']}")

    if face_history:
        print(f"\nRecommendation    : {overall_recommendation(final['confidence_score'], dominant_face, dominant_voice)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
