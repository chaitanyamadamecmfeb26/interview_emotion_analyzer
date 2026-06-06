"""
face_emotion/predict.py
Load trained CNN and run inference on a single image or a webcam frame.
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import tensorflow as tf

from utils.config import FACE_MODEL_PATH, FACE_EMOTIONS, IMG_SIZE

# Haar cascade for fast face detection
HAAR_XML = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class FaceEmotionPredictor:
    """Detect faces and classify emotions in BGR images."""

    def __init__(self, model_path: str = FACE_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Face model not found at {model_path}.\n"
                "Please run  python face_emotion/train.py  first."
            )
        self.model = tf.keras.models.load_model(model_path)
        self.face_detector = cv2.CascadeClassifier(HAAR_XML)

    def preprocess(self, gray_face: np.ndarray) -> np.ndarray:
        """Resize → normalise → add batch+channel dims."""
        face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE))
        face = face.astype("float32") / 255.0
        return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    def predict_frame(self, bgr_frame: np.ndarray):
        """
        Detect all faces in a BGR frame and return predictions.

        Returns
        -------
        list of dicts: [{x, y, w, h, emotion, confidence, probabilities}]
        """
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        results = []
        for (x, y, w, h) in faces:
            face_roi = gray[y: y + h, x: x + w]
            inp = self.preprocess(face_roi)
            probs = self.model.predict(inp, verbose=0)[0]
            emotion_idx = int(np.argmax(probs))
            results.append({
                "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                "emotion": FACE_EMOTIONS[emotion_idx],
                "confidence": float(probs[emotion_idx]),
                "probabilities": {e: float(p) for e, p in zip(FACE_EMOTIONS, probs)}
            })
        return results

    def annotate_frame(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Draw bounding boxes + emotion labels on a copy of the frame."""
        frame = bgr_frame.copy()
        results = self.predict_frame(frame)
        for r in results:
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]
            label = f"{r['emotion']} ({r['confidence']*100:.0f}%)"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(frame, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        return frame, results


# ── Quick smoke-test via webcam ───────────────────────────────────────────────
if __name__ == "__main__":
    predictor = FaceEmotionPredictor()
    cap = cv2.VideoCapture(0)
    print("Press  q  to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _ = predictor.annotate_frame(frame)
        cv2.imshow("Face Emotion", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
