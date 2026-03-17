import torch
import numpy as np
import librosa
import matplotlib.pyplot as plt
import tempfile
from PIL import Image
from torchvision import transforms
from models.audio_cnn.model import AudioCNN

DEVICE = torch.device("cpu")
MODEL_PATH = "models/audio_cnn/audio_model.pth"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

model = AudioCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def analyze_audio(audio_path):

    y, sr = librosa.load(audio_path, sr=None)

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Create image EXACTLY like training likely did
    fig = plt.figure(figsize=(3,3))
    plt.axis('off')
    plt.imshow(spec_db, aspect='auto', origin='lower')
    plt.tight_layout(pad=0)

    tmp_img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    plt.savefig(tmp_img.name, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    img = Image.open(tmp_img.name).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(img)
        soft = torch.softmax(out, dim=1)
        model_fake_prob = float(soft[0][0])

    mlcs = model_fake_prob

    return mlcs, {
        "Model Fake Probability": model_fake_prob
    }
