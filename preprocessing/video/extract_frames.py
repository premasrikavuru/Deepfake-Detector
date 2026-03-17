import os
import cv2

VIDEO_PATH = "datasets/celeb_df_video"
OUTPUT_PATH = "datasets/processed_video_frames"

FRAME_INTERVAL = 30  # approx 1 frame per second

def process_video(video_path, save_dir):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_INTERVAL == 0:
            frame = cv2.resize(frame, (224, 224))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            save_path = os.path.join(save_dir, f"{saved_count}.jpg")
            cv2.imwrite(save_path, gray, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            saved_count += 1

        frame_count += 1

    cap.release()


def process_dataset():
    for label in ["real", "fake"]:
        input_folder = os.path.join(VIDEO_PATH, label)
        output_folder = os.path.join(OUTPUT_PATH, label)

        os.makedirs(output_folder, exist_ok=True)

        for video_file in os.listdir(input_folder):
            video_path = os.path.join(input_folder, video_file)

            video_name = os.path.splitext(video_file)[0]
            save_dir = os.path.join(output_folder, video_name)
            os.makedirs(save_dir, exist_ok=True)

            process_video(video_path, save_dir)

            print(f"Processed: {video_file}")


if __name__ == "__main__":
    process_dataset()
