import os
import cv2

INPUT_VIDEO_DIR = "datasets/celeb_df_video"
OUTPUT_FRAME_DIR = "datasets/face_frames"

os.makedirs(OUTPUT_FRAME_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_faces_from_video(video_path, output_dir, num_frames=50):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // num_frames, 1)

    count = 0
    saved = 0

    while saved < num_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            # Take largest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (224, 224))

            filename = os.path.join(output_dir, f"{saved}.jpg")
            cv2.imwrite(filename, face)
            saved += 1

        count += step

    cap.release()


for label in ["real", "fake"]:
    input_folder = os.path.join(INPUT_VIDEO_DIR, label)
    output_folder = os.path.join(OUTPUT_FRAME_DIR, label)

    os.makedirs(output_folder, exist_ok=True)

    for video in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video)
        video_output_dir = os.path.join(output_folder, video.split(".")[0])
        os.makedirs(video_output_dir, exist_ok=True)

        print("Processing:", video_path)
        extract_faces_from_video(video_path, video_output_dir)

print("Face extraction complete.")
