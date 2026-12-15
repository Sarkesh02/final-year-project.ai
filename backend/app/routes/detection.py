from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import shutil
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.fusion_model import MultiModalDeepfakeDetector

router = APIRouter(prefix="/api", tags=["Deepfake Detection"])


@lru_cache(maxsize=1)
def get_detector() -> MultiModalDeepfakeDetector:
    return MultiModalDeepfakeDetector(device="cpu")


@router.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    suffix = Path(file.filename).suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Please upload .mp4, .avi, .mov, .mkv, or .webm.",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)

        detector = get_detector()
        result = detector.predict_video(tmp_path, num_frames=10)
        result["filename"] = file.filename
        return result

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        await file.close()
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)