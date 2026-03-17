import os
import random
import shutil

SOURCE = "datasets/celeb_df_video"
DEST = "datasets/video_split"

SPLIT_RATIO = 0.8

for label in ["real", "fake"]:
    source_folder = os.path.join(SOURCE, label)
    videos = os.listdir(source_folder)

    random.shuffle(videos)

    split_index = int(len(videos) * SPLIT_RATIO)

    train_videos = videos[:split_index]
    val_videos = videos[split_index:]

    for video in train_videos:
        os.makedirs(os.path.join(DEST, "train", label), exist_ok=True)
        shutil.copy(
            os.path.join(source_folder, video),
            os.path.join(DEST, "train", label, video)
        )

    for video in val_videos:
        os.makedirs(os.path.join(DEST, "val", label), exist_ok=True)
        shutil.copy(
            os.path.join(source_folder, video),
            os.path.join(DEST, "val", label, video)
        )

print("Video split complete.")
