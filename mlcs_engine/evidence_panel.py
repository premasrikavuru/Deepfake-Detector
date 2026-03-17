import numpy as np

# VIDEO EVIDENCE
def generate_video_evidence(fake_prob, frame_probs):

    variance = float(np.var(frame_probs))
    artifact_intensity = float(np.mean(np.abs(frame_probs - 0.5)))

    threshold = 0.4
    prediction = "FAKE" if fake_prob > threshold else "REAL"
    confidence = round(max(fake_prob, 1 - fake_prob) * 100, 2)

    evidence = {
        "prediction": prediction,
        "confidence": confidence,
        "fake_probability": round(fake_prob, 4),
        "frame_variance_score": round(variance, 4),
        "artifact_intensity_score": round(artifact_intensity, 4)
    }

    return evidence


# AUDIO EVIDENCE
def generate_audio_evidence(fake_prob):

    threshold = 0.5
    prediction = "FAKE" if fake_prob > threshold else "REAL"
    confidence = round(max(fake_prob, 1 - fake_prob) * 100, 2)

    evidence = {
        "prediction": prediction,
        "confidence": confidence,
        "fake_probability": round(fake_prob, 4),
        "artifact_intensity_score": round(abs(fake_prob - 0.5), 4)
    }

    return evidence
