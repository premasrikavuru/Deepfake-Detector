import os
import random
import shutil

SOURCE = "datasets/processed_video_frames"
DEST = "datasets/processed_video_frames_flat"

SAMPLES_PER_VIDEO = 5

for label in ["real", "fake"]:
    source_folder = os.path.join(SOURCE, label)
    dest_folder = os.path.join(DEST, label)

    os.makedirs(dest_folder, exist_ok=True)

    for video_folder in os.listdir(source_folder):
        video_path = os.path.join(source_folder, video_folder)

        if not os.path.isdir(video_path):
            continue

        frames = os.listdir(video_path)
        selected = random.sample(frames, min(SAMPLES_PER_VIDEO, len(frames)))

        for frame in selected:
            src = os.path.join(video_path, frame)
            new_name = f"{video_folder}_{frame}"
            dst = os.path.join(dest_folder, new_name)

            shutil.copy(src, dst)

print("Flattening Completed.")
