from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil
import tempfile

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.quality_guard import (
    AUDIO_EXTS,
    IMAGE_EXTS,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    VIDEO_EXTS,
    check_and_refine_image,
    check_and_refine_video_frames,
    check_audio_clarity,
    save_validated_upload,
)
from app.services.fusion_model import MultiModalDeepfakeDetector

router = APIRouter(prefix="/api", tags=["Deepfake Detection"])


@lru_cache(maxsize=1)
def get_detector() -> MultiModalDeepfakeDetector:
    return MultiModalDeepfakeDetector(device="cpu")


@router.get("/rules")
def get_upload_rules() -> dict:
    """Returns upload rules, supported formats, size caps, and clarity thresholds."""
    return {
        "image_only": {
            "endpoint": "POST /api/detect/image",
            "allowed_formats": sorted(IMAGE_EXTS),
            "max_size_mb": MAX_IMAGE_BYTES // (1024 * 1024),
            "min_resolution": "224x224",
            "clarity_policy": "Sharpness >= 100 accepted; 40-99 auto-refined; < 40 rejected.",
        },
        "video_only": {
            "endpoint": "POST /api/detect/video",
            "allowed_formats": sorted(VIDEO_EXTS),
            "max_size_mb": MAX_VIDEO_BYTES // (1024 * 1024),
            "min_resolution": "480x360",
            "clarity_policy": "Sharpness >= 90 accepted; 35-89 auto-refined; < 35 rejected.",
        },
        "audio_only": {
            "endpoint": "POST /api/detect/audio",
            "allowed_formats": sorted(AUDIO_EXTS),
            "max_size_mb": MAX_AUDIO_BYTES // (1024 * 1024),
            "duration_range_sec": "1.5s - 60s",
            "clarity_policy": "Requires audible speech (RMS >= 0.003) and SNR >= 6 dB.",
        },
        "combined_audio_video": {
            "endpoint": "POST /api/detect/combined",
            "description": "Upload a video file and a separate audio file together for 4-modality fusion.",
            "max_video_mb": MAX_VIDEO_BYTES // (1024 * 1024),
            "max_audio_mb": MAX_AUDIO_BYTES // (1024 * 1024),
        },
    }


@router.post("/detect/image")
async def detect_image_only(file: UploadFile = File(...)) -> dict:
    """Analyze a single image (Visual Spatial + 2D-FFT Frequency + Grad-CAM)."""
    tmp_dir = tempfile.mkdtemp()
    try:
        img_path = os.path.join(tmp_dir, file.filename or "upload.jpg")
        await save_validated_upload(file, IMAGE_EXTS, MAX_IMAGE_BYTES, img_path, "image")

        bgr = cv2.imread(img_path)
        refined_bgr, quality_report = check_and_refine_image(bgr)
        cv2.imwrite(img_path, refined_bgr)

        detector = get_detector()
        result = detector.predict_image(img_path)
        result["filename"] = file.filename
        result["quality_report"] = quality_report
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image inference failed: {exc}") from exc
    finally:
        await file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _sample_video_frames(vid_path: str, max_samples: int = 16) -> tuple[list, int, int]:
    cap = cv2.VideoCapture(vid_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while len(frames) < max_samples:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, width, height


@router.post("/detect/video")

async def detect_video_only(file: UploadFile = File(...)) -> dict:
    """Analyze a video file (Visual + Temporal + Frequency + embedded audio if available)."""
    tmp_dir = tempfile.mkdtemp()
    try:
        vid_path = os.path.join(tmp_dir, file.filename or "upload.mp4")
        await save_validated_upload(file, VIDEO_EXTS, MAX_VIDEO_BYTES, vid_path, "video")

        sample_frames, width, height = _sample_video_frames(vid_path)
        _, quality_report = check_and_refine_video_frames(sample_frames, width, height)

        detector = get_detector()
        result = detector.predict_video(
            vid_path,
            num_frames=10,
            auto_refine=quality_report["auto_refined"],
        )
        result["filename"] = file.filename
        result["quality_report"] = quality_report
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video inference failed: {exc}") from exc
    finally:
        await file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/detect/audio")
async def detect_audio_only(file: UploadFile = File(...)) -> dict:
    """Analyze a standalone audio file using the Log-Mel CNN forensics model."""
    tmp_dir = tempfile.mkdtemp()
    try:
        aud_path = os.path.join(tmp_dir, file.filename or "upload.wav")
        await save_validated_upload(file, AUDIO_EXTS, MAX_AUDIO_BYTES, aud_path, "audio")

        quality_report = check_audio_clarity(aud_path)

        detector = get_detector()
        result = detector.predict_audio(aud_path)
        result["filename"] = file.filename
        result["quality_report"] = quality_report
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio inference failed: {exc}") from exc
    finally:
        await file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/detect/combined")
async def detect_combined(
    video_file: UploadFile = File(...),
    audio_file: UploadFile = File(...),
) -> dict:
    """Analyze a video file and a separate audio file together (4-way fusion)."""
    tmp_dir = tempfile.mkdtemp()
    try:
        vid_path = os.path.join(tmp_dir, video_file.filename or "video.mp4")
        aud_path = os.path.join(tmp_dir, audio_file.filename or "audio.wav")

        await save_validated_upload(video_file, VIDEO_EXTS, MAX_VIDEO_BYTES, vid_path, "video")
        await save_validated_upload(audio_file, AUDIO_EXTS, MAX_AUDIO_BYTES, aud_path, "audio")

        sample_frames, width, height = _sample_video_frames(vid_path)
        _, video_quality = check_and_refine_video_frames(sample_frames, width, height)
        audio_quality = check_audio_clarity(aud_path)

        detector = get_detector()
        result = detector.predict_combined(
            vid_path,
            aud_path,
            num_frames=10,
            auto_refine=video_quality["auto_refined"],
        )
        result["filenames"] = {
            "video": video_file.filename,
            "audio": audio_file.filename,
        }
        result["quality_report"] = {
            "video": video_quality,
            "audio": audio_quality,
        }
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Combined inference failed: {exc}") from exc
    finally:
        await video_file.close()
        await audio_file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
