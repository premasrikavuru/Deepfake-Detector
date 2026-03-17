import os
import shutil

SOURCE_DIR = "datasets/face_frames"
DEST_DIR = "datasets/face_frames_flat"

os.makedirs(DEST_DIR, exist_ok=True)

for label in ["real", "fake"]:
    src_label = os.path.join(SOURCE_DIR, label)
    dst_label = os.path.join(DEST_DIR, label)
    os.makedirs(dst_label, exist_ok=True)

    for video_folder in os.listdir(src_label):
        video_path = os.path.join(src_label, video_folder)

        for img in os.listdir(video_path):
            src_img = os.path.join(video_path, img)
            dst_img = os.path.join(dst_label, f"{video_folder}_{img}")
            shutil.copy(src_img, dst_img)

print("Flattening complete.")
