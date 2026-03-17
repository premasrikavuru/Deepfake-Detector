import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

AUDIO_PATH = "datasets/fake_or_real_audio"
OUTPUT_PATH = "datasets/processed_audio_spectrograms"

def generate_spectrogram(audio_path, save_path):
    y, sr = librosa.load(audio_path, duration=5)  # only first 5 seconds
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)

    plt.figure(figsize=(3,3))
    plt.axis('off')
    plt.imshow(spec_db, aspect='auto', origin='lower')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()


def process_dataset():
    for label in ["real", "fake"]:
        input_folder = os.path.join(AUDIO_PATH, label)
        output_folder = os.path.join(OUTPUT_PATH, label)

        os.makedirs(output_folder, exist_ok=True)

        for audio_file in os.listdir(input_folder):
            audio_path = os.path.join(input_folder, audio_file)

            save_path = os.path.join(
                output_folder,
                os.path.splitext(audio_file)[0] + ".jpg"
            )

            generate_spectrogram(audio_path, save_path)
            print(f"Processed: {audio_file}")


if __name__ == "__main__":
    process_dataset()
