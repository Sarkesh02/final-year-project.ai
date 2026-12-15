import os
import glob
import random
import cv2# type: ignore[import-not-found]

# Paths relative to backend/
REAL_VIDEOS_DIR = "dataset_download/original_sequences/youtube/c23/videos"
FAKE_VIDEOS_DIR = "dataset_download/manipulated_sequences/Deepfakes/c23/videos"
OUTPUT_BASE = "storage/dataset"

FRAMES_PER_VIDEO = 15
IMG_SIZE = 224
TRAIN_SPLIT = 0.8
SEED = 42

# OpenCV built-in Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def process_video_list(video_paths, split_name, label_name):
    save_dir = os.path.join(OUTPUT_BASE, split_name, label_name)
    os.makedirs(save_dir, exist_ok=True)
    saved_count = 0

    for vid_path in video_paths:
        vid_name = os.path.splitext(os.path.basename(vid_path))[0]
        cap = cv2.VideoCapture(vid_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            continue

        # Pick evenly spaced frame indices
        step = max(1, total_frames // FRAMES_PER_VIDEO)
        target_indices = set(range(0, total_frames, step))

        frame_idx = 0
        extracted = 0
        while cap.isOpened() and extracted < FRAMES_PER_VIDEO:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in target_indices:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )

                if len(faces) > 0:
                    # Pick largest detected face
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

                    # Add 20% margin around face
                    pad_w, pad_h = int(0.2 * w), int(0.2 * h)
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    x2 = min(frame.shape[1], x + w + pad_w)
                    y2 = min(frame.shape[0], y + h + pad_h)

                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size > 0:
                        face_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
                        out_file = os.path.join(
                            save_dir, f"{vid_name}_f{frame_idx:04d}.jpg"
                        )
                        cv2.imwrite(out_file, face_resized)
                        saved_count += 1
                        extracted += 1

            frame_idx += 1
        cap.release()

    print(f"[{split_name}/{label_name}] Saved {saved_count} face images.")

def main():
    random.seed(SEED)

    for label_name, vid_dir in [("real", REAL_VIDEOS_DIR), ("fake", FAKE_VIDEOS_DIR)]:
        videos = sorted(glob.glob(os.path.join(vid_dir, "*.mp4")))
        if not videos:
            print(f"ERROR: No .mp4 videos found in {vid_dir}")
            continue

        random.shuffle(videos)
        split_idx = int(len(videos) * TRAIN_SPLIT)
        train_videos = videos[:split_idx]
        val_videos = videos[split_idx:]

        print(f"Processing {label_name}: {len(train_videos)} train videos, {len(val_videos)} val videos")
        process_video_list(train_videos, "train", label_name)
        process_video_list(val_videos, "val", label_name)

if __name__ == "__main__":
    main()