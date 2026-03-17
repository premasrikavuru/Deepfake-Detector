import torch
import torch.nn as nn
import librosa
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tempfile
import os
import torchvision.transforms as transforms
import json

MODEL_PATH = "models/audio_cnn/audio_model.pth"
STATS_PATH = "models/audio_cnn/audio_reference_stats.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------
# AUDIO CNN MODEL
# ---------------------------------------------------
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 54 * 54, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.model(x)


model = AudioCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ---------------------------------------------------
# LOAD DATASET-DERIVED REFERENCE STATISTICS
# ---------------------------------------------------
with open(STATS_PATH, "r") as f:
    REF_STATS = json.load(f)

# ---------------------------------------------------
# STATISTICAL DISTANCE FUNCTION
# ---------------------------------------------------
def distribution_distance(value, mean, std):
    return abs(value - mean) / (std + 1e-6)

# ---------------------------------------------------
# MLCS PARAMETER COMPUTATION
# ---------------------------------------------------
def compute_audio_parameters(y, sr, real_prob, fake_prob):

    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    zero_crossing_rate = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    root_mean_square_energy = float(np.mean(librosa.feature.rms(y=y)))
    mfcc_variability = float(np.var(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)))

    features = {
        "Spectral Centroid Deviation": spectral_centroid,
        "Zero Crossing Rate Irregularity": zero_crossing_rate,
        "Root Mean Square Energy Instability": root_mean_square_energy,
        "MFCC Variability Deviation": mfcc_variability
    }

    parameter_scores = {}
    total_score = 0

    # ---------------------------------------------
    # Statistical Risk (Real vs Fake Proximity)
    # ---------------------------------------------
    for feature_name, value in features.items():

        key = None
        if "Centroid" in feature_name:
            key = "centroid"
        elif "Zero Crossing" in feature_name:
            key = "zcr"
        elif "Root Mean" in feature_name:
            key = "rms"
        elif "MFCC" in feature_name:
            key = "mfcc_var"

        real_dist = distribution_distance(
            value,
            REF_STATS["real"][key]["mean"],
            REF_STATS["real"][key]["std"]
        )

        fake_dist = distribution_distance(
            value,
            REF_STATS["fake"][key]["mean"],
            REF_STATS["fake"][key]["std"]
        )

        # Risk ratio (closer to fake = higher score)
        risk_ratio = fake_dist / (real_dist + fake_dist + 1e-6)
        score = float(risk_ratio * 100)

        parameter_scores[feature_name] = score
        total_score += score

    # ---------------------------------------------
    # Model Probability Alignment
    # ---------------------------------------------
    model_risk_score = float(fake_prob * 100)
    parameter_scores["Neural Network Deepfake Confidence"] = model_risk_score
    total_score += model_risk_score

    # ---------------------------------------------
    # Final MLCS Score (0–100)
    # ---------------------------------------------
    mlcs_score = total_score / len(parameter_scores)

    if mlcs_score < 50:
        mlcs_label = "AUTHENTIC AUDIO"
    else:
        mlcs_label = "DEEPFAKE AUDIO"

    return parameter_scores, float(mlcs_score), mlcs_label

# ---------------------------------------------------
# MAIN ANALYSIS FUNCTION
# ---------------------------------------------------
def analyze_audio(audio_path):

    y, sr = librosa.load(audio_path, duration=5)

    # Create mel-spectrogram image for CNN
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)

    temp_img = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    temp_path = temp_img.name
    temp_img.close()

    plt.figure(figsize=(3, 3))
    plt.axis("off")
    plt.imshow(spec_db, aspect='auto', origin='lower')
    plt.savefig(temp_path, bbox_inches='tight', pad_inches=0)
    plt.close()

    image = Image.open(temp_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        prob = torch.softmax(output, dim=1)

    fake_prob = float(prob[0][0])
    real_prob = float(prob[0][1])

    prediction = "REAL" if real_prob > fake_prob else "FAKE"

    # Compute MLCS
    parameters, mlcs_score, mlcs_label = compute_audio_parameters(
        y, sr, real_prob, fake_prob
    )

    # Audio features for visualizations
    spectral_centroid_vec = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zero_crossing_rate_vec = librosa.feature.zero_crossing_rate(y=y)[0]
    rms_energy_vec = librosa.feature.rms(y=y)[0]
    
    # MFCC per-frame variance across time
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_var_vec = np.var(mfcc, axis=0)

    return {
        "prediction": prediction,
        "real_probability": real_prob,
        "fake_probability": fake_prob,
        "parameters": parameters,
        "mlcs_score": mlcs_score,
        "mlcs_label": mlcs_label,
        "visual_data": {
            "spectrogram_path": temp_path,
            "spectral_centroid": spectral_centroid_vec,
            "zero_crossing_rate": zero_crossing_rate_vec,
            "rms_energy": rms_energy_vec,
            "mfcc_variability": mfcc_var_vec
        }
    }
