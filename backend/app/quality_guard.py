import os
import cv2
import numpy as np
import librosa
from fastapi import UploadFile, HTTPException

# Allowed extensions per modality
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

# Size limits in bytes
MAX_IMAGE_BYTES = 15 * 1024 * 1024    # 15 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024    # 25 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024   # 100 MB

# Sharpness thresholds (Laplacian variance)
IMAGE_SHARP_OK = 100.0
IMAGE_SHARP_MIN = 40.0
VIDEO_SHARP_OK = 90.0
VIDEO_SHARP_MIN = 35.0


async def save_validated_upload(
    upload: UploadFile,
    allowed_exts: set[str],
    max_bytes: int,
    dest_path: str,
    media_label: str,
) -> int:
    """Streams an upload to disk while enforcing extension and maximum size limits."""
    ext = os.path.splitext(upload.filename or "")[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported {media_label} format '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}",
        )

    total_bytes = 0
    with open(dest_path, "wb") as out:
        while chunk := await upload.read(1024 * 1024):  # 1 MB chunks
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                out.close()
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                max_mb = max_bytes // (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"The {media_label} exceeds the uploading level ({max_mb} MB limit) and cannot be uploaded.",
                )
            out.write(chunk)

    if total_bytes == 0:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise HTTPException(status_code=400, detail=f"Uploaded {media_label} file is empty.")

    return total_bytes


def compute_sharpness(bgr_img: np.ndarray) -> float:
    """Measures image sharpness using variance of the Laplacian."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def refine_visual_frame(bgr_img: np.ndarray) -> np.ndarray:
    """Enhances slightly blurry or low-contrast frames via CLAHE + Unsharp Masking."""
    # 1. Adaptive contrast enhancement in LAB color space
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # 2. Unsharp mask sharpening
    gaussian = cv2.GaussianBlur(enhanced_bgr, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(enhanced_bgr, 1.5, gaussian, -0.5, 0)
    return sharpened


def check_and_refine_image(bgr_img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Validates resolution and sharpness; refines mild blur or rejects unclear images."""
    if bgr_img is None:
        raise HTTPException(status_code=400, detail="The image does not meet the required format or is corrupted.")

    h, w = bgr_img.shape[:2]
    if h < 224 or w < 224:
        raise HTTPException(
            status_code=422,
            detail=f"The image does not meet the required resolution (minimum 224x224, got {w}x{h}).",
        )

    sharpness = compute_sharpness(bgr_img)
    if sharpness < IMAGE_SHARP_MIN:
        raise HTTPException(
            status_code=422,
            detail="The image does not meet the required clarity (too blurry for reliable forensic analysis).",
        )

    refined = False
    if sharpness < IMAGE_SHARP_OK:
        bgr_img = refine_visual_frame(bgr_img)
        refined = True

    return bgr_img, {
        "sharpness_score": round(sharpness, 2),
        "auto_refined": refined,
        "resolution": f"{w}x{h}",
    }


def check_and_refine_video_frames(frames: list[np.ndarray], width: int, height: int) -> tuple[list[np.ndarray], dict]:
    """Validates video resolution and frame clarity; refines mild blur or rejects unclear videos."""
    if height < 360 or width < 480:
        raise HTTPException(
            status_code=422,
            detail=f"The video does not meet the required resolution (minimum 480x360, got {width}x{height}).",
        )

    if not frames:
        raise HTTPException(
            status_code=422,
            detail="The video does not meet the required clarity (no readable frames or faces detected).",
        )

    scores = [compute_sharpness(f) for f in frames]
    avg_sharpness = float(np.mean(scores))

    if avg_sharpness < VIDEO_SHARP_MIN:
        raise HTTPException(
            status_code=422,
            detail="The video does not meet the required clarity (excessive blur or low visual detail).",
        )

    refined = False
    processed_frames = []
    if avg_sharpness < VIDEO_SHARP_OK:
        processed_frames = [refine_visual_frame(f) for f in frames]
        refined = True
    else:
        processed_frames = frames

    return processed_frames, {
        "avg_sharpness_score": round(avg_sharpness, 2),
        "auto_refined": refined,
        "resolution": f"{width}x{height}",
    }


def check_audio_clarity(audio_path: str) -> dict:
    """Validates duration, volume (RMS energy), and signal-to-noise ratio of an audio file."""
    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="The audio does not meet the required format or could not be decoded.",
        )

    duration = len(y) / sr
    if duration < 1.5:
        raise HTTPException(
            status_code=422,
            detail="The audio does not meet the required duration (minimum 1.5 seconds of speech).",
        )
    if duration > 60.0:
        raise HTTPException(
            status_code=413,
            detail="The audio exceeds the uploading level (60 seconds maximum) and cannot be uploaded.",
        )

    rms = float(np.sqrt(np.mean(y**2)))
    if rms < 0.003:
        raise HTTPException(
            status_code=422,
            detail="The audio does not meet the required clarity (silent or volume too low).",
        )

    # Estimate SNR using top 10% signal energy vs bottom 20% noise floor
    frame_rms = librosa.feature.rms(y=y)[0]
    signal_level = float(np.percentile(frame_rms, 90)) + 1e-8
    noise_floor = float(np.percentile(frame_rms, 20)) + 1e-8
    snr_db = 20.0 * np.log10(signal_level / noise_floor)

    if snr_db < 6.0:
        raise HTTPException(
            status_code=422,
            detail="The audio does not meet the required clarity (excessive background noise).",
        )

    return {
        "duration_sec": round(duration, 2),
        "snr_db": round(float(snr_db), 2),
        "sample_rate": sr,
    }