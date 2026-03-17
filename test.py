import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms, models
import os
import matplotlib.pyplot as plt

# CONFIG
MODEL_PATH = "models/visual_cnn/visual_model.pth"
VIDEO_PATH = "datasets/celeb_df_video/real/00055.mp4"   # Change this to your test video
IMAGE_SIZE = 160
NUM_FRAMES = 30

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# LOAD MODEL
model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(model.last_channel, 2)
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

print("MobileNetV2 Model loaded successfully")

# TRANSFORM
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# FACE DETECTOR
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_faces(video_path, num_frames=30):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // num_frames, 1)

    faces_list = []
    count = 0

    while len(faces_list) < num_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face = frame[y:y+h, x:x+w]
            faces_list.append(face)

        count += step

    cap.release()
    return faces_list

# PREDICTION
faces = extract_faces(VIDEO_PATH, NUM_FRAMES)

if len(faces) == 0:
    print("No faces detected.")
    exit()

probabilities = []

with torch.no_grad():
    for face in faces:
        img = transform(face).unsqueeze(0).to(device)
        output = model(img)
        prob = torch.softmax(output, dim=1)
        probabilities.append(prob.cpu().numpy()[0])

probabilities = np.array(probabilities)

fake_scores = probabilities[:, 0]
real_scores = probabilities[:, 1]

mean_fake = np.mean(fake_scores)
mean_real = np.mean(real_scores)

std_real = np.std(real_scores)

suspicious_frames = np.sum(real_scores < 0.5)
suspicious_ratio = suspicious_frames / len(real_scores)

mean_prob = np.mean(probabilities, axis=0)[0]

THRESHOLD = 0.75

if mean_real > THRESHOLD:
    print("Prediction: REAL")
else:
    print("Prediction: FAKE")

print("\n------ EVIDENCE PANEL ------")
print(f"Average Real Probability: {mean_real:.4f}")
print(f"Average Fake Probability: {mean_fake:.4f}")
print(f"Confidence Std Dev: {std_real:.4f}")
print(f"Suspicious Frame Ratio: {suspicious_ratio:.2f}")
print("----------------------------")

plt.plot(real_scores)
plt.axhline(y=THRESHOLD, linestyle='--')
plt.title("Frame-wise Real Probability")
plt.xlabel("Frame Index")
plt.ylabel("Real Probability")
plt.show()