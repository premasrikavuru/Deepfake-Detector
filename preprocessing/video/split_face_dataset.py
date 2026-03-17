import os
import shutil
import random

SOURCE_DIR = "datasets/face_frames"
DEST_DIR = "datasets/face_frames_split"
SPLIT_RATIO = 0.8

for label in ["real", "fake"]:
    src_label = os.path.join(SOURCE_DIR, label)
    videos = os.listdir(src_label)

    random.shuffle(videos)

    split_index = int(len(videos) * SPLIT_RATIO)
    train_videos = videos[:split_index]
    val_videos = videos[split_index:]

    for video in train_videos:
        src_video = os.path.join(src_label, video)
        dst_video = os.path.join(DEST_DIR, "train", label, video)
        shutil.copytree(src_video, dst_video, dirs_exist_ok=True)

    for video in val_videos:
        src_video = os.path.join(src_label, video)
        dst_video = os.path.join(DEST_DIR, "val", label, video)
        shutil.copytree(src_video, dst_video, dirs_exist_ok=True)

print("Split complete.")
