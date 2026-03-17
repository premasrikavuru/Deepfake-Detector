import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms, models
import librosa

MODEL_PATH = "models/visual_cnn/visual_model.pth"
IMAGE_SIZE = 160
NUM_FRAMES = 30
THRESHOLD = 0.65

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# LOAD TRAINED MODEL
# ============================
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(model.last_channel, 2)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ============================
# ANALYZE VIDEO
# ============================
def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // NUM_FRAMES, 1)

    real_scores = []
    laplacian_vals = []
    temporal_vals = []
    face_structure_vals = []

    prev_gray = None
    count = 0

    while len(real_scores) < NUM_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 🔹 Spatial Sharpness
        laplacian_vals.append(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 🔹 Temporal Instability
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            temporal_vals.append(np.var(diff))
        prev_gray = gray

        # 🔹 Face Structure Consistency
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
            face = gray[y:y+h, x:x+w]
            face_structure_vals.append(cv2.Laplacian(face, cv2.CV_64F).var())

            # Neural Network
            img = transform(frame[y:y+h, x:x+w]).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(img)
                prob = torch.softmax(output, dim=1)
                real_scores.append(prob.cpu().numpy()[0][1])

        count += step

    cap.release()
    if len(real_scores) == 0:
        return None

    # ============================
    # MLCS CALCULATION
    # ============================
    mean_real = float(np.mean(real_scores))
    prediction = "REAL" if mean_real > THRESHOLD else "FAKE"

    deepfake_confidence_vec = [1 - r for r in real_scores]  # per-frame
    lap_norm_vec = [min(l/300,1.0) for l in laplacian_vals]
    temp_norm_vec = [min(t/50,1.0) for t in temporal_vals] + [0]*(len(real_scores)-len(temporal_vals))
    face_norm_vec = [min(f/100,1.0) for f in face_structure_vals] + [0]*(len(real_scores)-len(face_structure_vals))

    # Weighted MLCS per frame
    mlcs_frame_scores = [
        0.6*deepfake_confidence_vec[i]*100 +
        0.2*lap_norm_vec[i]*100 +
        0.1*temp_norm_vec[i]*100 +
        0.1*face_norm_vec[i]*100
        for i in range(len(real_scores))
    ]

    mlcs_score = round(float(np.mean(mlcs_frame_scores)),2)
    mlcs_label = "REAL VIDEO" if mlcs_score < 50 else "DEEPFAKE VIDEO"

    # ============================
    # Return
    # ============================
    return {
        "prediction": prediction,
        "real_probability": mean_real,
        "mlcs_score": mlcs_score,
        "mlcs_label": mlcs_label,
        "parameters": {
            "Neural Network Confidence": round(np.mean(deepfake_confidence_vec)*100,2),
            "Spatial Frame Integrity": round(np.mean(lap_norm_vec)*100,2),
            "Temporal Stability": round(np.mean(temp_norm_vec)*100,2),
            "Face Structural Consistency": round(np.mean(face_norm_vec)*100,2),
            "Weighted MLCS Mean": mlcs_score
        },
        "visual_data": {
            "deepfake_confidence": deepfake_confidence_vec,
            "laplacian": lap_norm_vec,
            "temporal": temp_norm_vec,
            "face_structure": face_norm_vec,
            "mlcs_frame_scores": mlcs_frame_scores
        }
    }
