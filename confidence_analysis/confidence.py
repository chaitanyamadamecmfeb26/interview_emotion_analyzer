"""
confidence_analysis/confidence.py
Estimate interview confidence from face + voice signals.

Formula:
    Confidence = 0.4 × Voice Stability
               + 0.3 × Eye Contact Score
               + 0.3 × Speech Fluency

All sub-scores are in [0, 1].
"""

import numpy as np
from utils.config import W_VOICE_STABILITY, W_EYE_CONTACT, W_SPEECH_FLUENCY


# ── Helper scorers ────────────────────────────────────────────────────────────

def voice_stability_score(voice_results: list[dict]) -> float:
    """
    Stability = fraction of consecutive frames with the same predicted emotion.
    A steady voice is more confident than one that swings between emotions.

    Parameters
    ----------
    voice_results : list of prediction dicts from VoiceEmotionPredictor
    """
    if len(voice_results) < 2:
        return 0.5  # not enough data – neutral score

    emotions = [r["emotion"] for r in voice_results]
    same = sum(1 for a, b in zip(emotions, emotions[1:]) if a == b)
    return same / (len(emotions) - 1)


def eye_contact_score(face_results_per_frame: list) -> float:
    """
    Proxy eye-contact score:
      • Frames where a face was detected AND emotion is not 'fear'/'sad'
        are counted as 'engaged'.

    Parameters
    ----------
    face_results_per_frame : list of lists (output of predict_frame per frame)
    """
    if not face_results_per_frame:
        return 0.5

    engaged = 0
    for frame_faces in face_results_per_frame:
        if frame_faces:           # at least one face detected
            top_face = frame_faces[0]
            if top_face["emotion"] not in ("fear", "sad"):
                engaged += 1
    return engaged / len(face_results_per_frame)


def speech_fluency_score(voice_confidences: list[float]) -> float:
    """
    Fluency proxy = mean prediction confidence of the voice model.
    Higher = more decisive/clear audio.

    Parameters
    ----------
    voice_confidences : list of per-segment model confidence values
    """
    if not voice_confidences:
        return 0.5
    return float(np.mean(voice_confidences))


# ── Main estimator ────────────────────────────────────────────────────────────

def compute_confidence(voice_results: list[dict],
                       face_results_per_frame: list,
                       voice_confidences: list[float] = None) -> dict:
    """
    Compute a final interview confidence report.

    Returns
    -------
    dict:
        voice_stability  : float [0,1]
        eye_contact      : float [0,1]
        speech_fluency   : float [0,1]
        confidence_score : float [0,100]  (the headline number)
        stress_level     : str   (Low / Medium / High)
        communication    : str   (Poor / Fair / Good / Excellent)
    """
    if voice_confidences is None:
        voice_confidences = [r.get("confidence", 0.5) for r in voice_results]

    vs = voice_stability_score(voice_results)
    ec = eye_contact_score(face_results_per_frame)
    sf = speech_fluency_score(voice_confidences)

    score = (W_VOICE_STABILITY * vs +
             W_EYE_CONTACT     * ec +
             W_SPEECH_FLUENCY  * sf) * 100

    # Map score to qualitative labels
    if score >= 75:
        stress    = "Low"
        comms     = "Excellent"
    elif score >= 55:
        stress    = "Medium"
        comms     = "Good"
    elif score >= 35:
        stress    = "Medium"
        comms     = "Fair"
    else:
        stress    = "High"
        comms     = "Poor"

    return {
        "voice_stability":  round(vs * 100, 1),
        "eye_contact":      round(ec * 100, 1),
        "speech_fluency":   round(sf * 100, 1),
        "confidence_score": round(score, 1),
        "stress_level":     stress,
        "communication":    comms
    }


def overall_recommendation(confidence_score: float,
                            dominant_face_emotion: str,
                            dominant_voice_emotion: str) -> str:
    """Generate a one-line interview recommendation string."""
    if confidence_score >= 70:
        verdict = "Recommended"
    elif confidence_score >= 45:
        verdict = "Consider"
    else:
        verdict = "Not Recommended"

    return (
        f"Candidate appeared {dominant_face_emotion} (face) / "
        f"{dominant_voice_emotion} (voice). "
        f"Overall: {verdict}."
    )
