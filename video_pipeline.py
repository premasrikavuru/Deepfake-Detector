import torch
import numpy as np
import cv2
import os
from PIL import Image
from torchvision import transforms
from models.visual_cnn.model import get_visual_model

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160
MODEL_PATH = "models/visual_cnn/visual_model.pth"

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

model = get_visual_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def analyze_video(video_path):

    cap = cv2.VideoCapture(video_path)
    probs = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # sample every 10th frame
        if frame_count % 10 == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            img = transform(img).unsqueeze(0)

            with torch.no_grad():
                out = model(img)
                soft = torch.softmax(out, dim=1)
                fake_prob = float(soft[0][0])
                probs.append(fake_prob)

        frame_count += 1

    cap.release()

    if len(probs) == 0:
        return 0.0, {}

    model_fake_prob = float(np.mean(probs))

    return model_fake_prob, {
        "Model Fake Probability": model_fake_prob
    }
