from __future__ import annotations

from pathlib import Path
from typing import List, Union

import cv2  # type: ignore[import-not-found]
from PIL import Image

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml" 
)


def extract_face_crops(
    video_path: Union[str, Path],
    num_frames: int = 10,
    img_size: int = 224,
) -> List[Image.Image]:
    """Sample evenly spaced frames from a video and return cropped 224x224 RGB PIL faces."""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

    step = max(1, total_frames // (num_frames * 2))
    target_indices = set(range(0, total_frames, step))

    faces_out: List[Image.Image] = []
    frame_idx = 0

    while cap.isOpened() and len(faces_out) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in target_indices:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = FACE_CASCADE.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            if len(detections) > 0:
                x, y, w, h = max(detections, key=lambda b: b[2] * b[3])
                pad_w, pad_h = int(0.2 * w), int(0.2 * h)
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(frame.shape[1], x + w + pad_w)
                y2 = min(frame.shape[0], y + h + pad_h)

                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    resized = cv2.resize(crop, (img_size, img_size))
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    faces_out.append(Image.fromarray(rgb))

        frame_idx += 1

    cap.release()
    return faces_out
