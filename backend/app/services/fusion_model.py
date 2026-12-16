from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
from PIL import Image
import torch

from app.models.audio_model import load_audio_model
from app.models.frequency_model import compute_fft_spectrum, load_frequency_model
from app.models.temporal_model import load_temporal_model
from app.models.visual_model import get_eval_transform, load_visual_model
from app.quality_guard import refine_visual_frame
from app.services.audio_extractor import extract_mel_spectrogram
from app.services.gradcam import generate_gradcam_base64
from app.services.video_extractor import FACE_CASCADE, extract_face_crops

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "storage" / "models"


def _extract_single_face_crop(image_path: Union[str, Path], img_size: int = 224) -> Image.Image:
    """Detect and crop the largest face from a single image."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError("Could not decode image file.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detections = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(detections) == 0:
        raise ValueError("The image does not meet the required clarity (no clear front-facing face detected).")

    x, y, w, h = max(detections, key=lambda b: b[2] * b[3])
    pad_w, pad_h = int(0.2 * w), int(0.2 * h)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(bgr.shape[1], x + w + pad_w)
    y2 = min(bgr.shape[0], y + h + pad_h)

    crop = bgr[y1:y2, x1:x2]
    resized = cv2.resize(crop, (img_size, img_size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _apply_refinement_to_faces(faces: List[Image.Image]) -> List[Image.Image]:
    """Apply CLAHE + unsharp mask refinement to PIL face crops."""
    refined_faces: List[Image.Image] = []
    for pil_img in faces:
        bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        refined_bgr = refine_visual_frame(bgr)
        refined_rgb = cv2.cvtColor(refined_bgr, cv2.COLOR_BGR2RGB)
        refined_faces.append(Image.fromarray(refined_rgb))
    return refined_faces


class MultiModalDeepfakeDetector:
    """4-modality ensemble (Visual + Temporal + Frequency + Audio) with Grad-CAM explainability."""

    def __init__(self, device: Optional[Union[str, torch.device]] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.eval_transform = get_eval_transform()

        self.visual_model = load_visual_model(MODELS_DIR / "visual_model.pth", device=self.device)
        self.temporal_model = load_temporal_model(MODELS_DIR / "temporal_model.pth", device=self.device)
        self.frequency_model = load_frequency_model(MODELS_DIR / "frequency_model.pth", device=self.device)
        self.audio_model = load_audio_model(MODELS_DIR / "audio_model.pth", device=self.device)

    def predict_image(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Image-only detection using Visual Spatial (ResNet18) + Frequency (2D-FFT) + Grad-CAM."""
        face = _extract_single_face_crop(image_path)

        with torch.no_grad():
            img_tensor = self.eval_transform(face).unsqueeze(0).to(self.device)
            visual_fake_prob = float(self.visual_model.predict_proba(img_tensor)[0, 1].item())

            freq_tensor = compute_fft_spectrum(face).unsqueeze(0).to(self.device)
            freq_fake_prob = float(self.frequency_model.predict_proba(freq_tensor)[0, 1].item())

        weights = {"visual": 0.75, "temporal": 0.0, "frequency": 0.25, "audio": 0.0}
        fused_fake_prob = (
            weights["visual"] * visual_fake_prob
            + weights["frequency"] * freq_fake_prob
        )

        is_fake = fused_fake_prob >= 0.5
        verdict = "FAKE" if is_fake else "REAL"
        confidence = fused_fake_prob if is_fake else (1.0 - fused_fake_prob)

        gradcam_uri = generate_gradcam_base64(
            model=self.visual_model,
            face_image=face,
            device=self.device,
        )

        return {
            "mode": "image_only",
            "verdict": verdict,
            "confidence": round(confidence * 100.0, 2),
            "fake_probability": round(fused_fake_prob * 100.0, 2),
            "has_audio": False,
            "modalities": {
                "visual": round(visual_fake_prob * 100.0, 2),
                "temporal": None,
                "frequency": round(freq_fake_prob * 100.0, 2),
                "audio": None,
            },
            "weights": weights,
            "gradcam_image": gradcam_uri,
        }

    def predict_audio(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """Audio-only detection using the Log-Mel Spectrogram CNN."""
        mel_tensor = extract_mel_spectrogram(audio_path)
        if mel_tensor is None:
            raise ValueError("The audio does not meet the required clarity (could not extract speech features).")

        with torch.no_grad():
            mel_batch = mel_tensor.unsqueeze(0).to(self.device)
            audio_fake_prob = float(self.audio_model.predict_proba(mel_batch)[0, 1].item())

        weights = {"visual": 0.0, "temporal": 0.0, "frequency": 0.0, "audio": 1.0}
        is_fake = audio_fake_prob >= 0.5
        verdict = "FAKE" if is_fake else "REAL"
        confidence = audio_fake_prob if is_fake else (1.0 - audio_fake_prob)

        return {
            "mode": "audio_only",
            "verdict": verdict,
            "confidence": round(confidence * 100.0, 2),
            "fake_probability": round(audio_fake_prob * 100.0, 2),
            "has_audio": True,
            "modalities": {
                "visual": None,
                "temporal": None,
                "frequency": None,
                "audio": round(audio_fake_prob * 100.0, 2),
            },
            "weights": weights,
            "gradcam_image": None,
        }

    def predict_video(
        self,
        video_path: Union[str, Path],
        num_frames: int = 10,
        auto_refine: bool = False,
        override_audio_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Video detection (with optional external audio track for combined mode)."""
        video_path = Path(video_path)
        faces: List[Image.Image] = extract_face_crops(video_path, num_frames=num_frames)
        if not faces:
            raise ValueError("The video does not meet the required clarity (no clear faces detected).")

        if auto_refine:
            faces = _apply_refinement_to_faces(faces)

        with torch.no_grad():
            # 1. Visual CNN (spatial frame average)
            frame_tensors = torch.stack([self.eval_transform(img) for img in faces]).to(self.device)
            visual_probs = self.visual_model.predict_proba(frame_tensors)[:, 1]
            visual_fake_prob = float(visual_probs.mean().item())
            most_suspicious_idx = int(torch.argmax(visual_probs).item())

            # 2. Temporal CNN+GRU (sequence dynamics)
            seq_tensor = frame_tensors.unsqueeze(0)
            temporal_fake_prob = float(self.temporal_model.predict_proba(seq_tensor)[0, 1].item())

            # 3. Frequency 2D-FFT CNN (spectral artifacts across frames)
            freq_tensors = torch.stack([compute_fft_spectrum(img) for img in faces]).to(self.device)
            freq_fake_prob = float(self.frequency_model.predict_proba(freq_tensors)[:, 1].mean().item())

            # 4. Audio Mel-Spectrogram CNN (external audio if provided, otherwise video's audio track)
            audio_source = override_audio_path if override_audio_path is not None else video_path
            mel_tensor = extract_mel_spectrogram(audio_source)
            has_audio = mel_tensor is not None
            audio_fake_prob: Optional[float] = None
            if has_audio:
                mel_batch = mel_tensor.unsqueeze(0).to(self.device)
                audio_fake_prob = float(self.audio_model.predict_proba(mel_batch)[0, 1].item())

        if has_audio and audio_fake_prob is not None:
            weights = {"visual": 0.45, "temporal": 0.20, "frequency": 0.15, "audio": 0.20}
            fused_fake_prob = (
                weights["visual"] * visual_fake_prob
                + weights["temporal"] * temporal_fake_prob
                + weights["frequency"] * freq_fake_prob
                + weights["audio"] * audio_fake_prob
            )
        else:
            weights = {"visual": 0.55, "temporal": 0.25, "frequency": 0.20, "audio": 0.0}
            fused_fake_prob = (
                weights["visual"] * visual_fake_prob
                + weights["temporal"] * temporal_fake_prob
                + weights["frequency"] * freq_fake_prob
            )

        is_fake = fused_fake_prob >= 0.5
        verdict = "FAKE" if is_fake else "REAL"
        confidence = fused_fake_prob if is_fake else (1.0 - fused_fake_prob)

        gradcam_uri = generate_gradcam_base64(
            model=self.visual_model,
            face_image=faces[most_suspicious_idx],
            device=self.device,
        )

        return {
            "mode": "combined_audio_video" if override_audio_path is not None else "video_only",
            "verdict": verdict,
            "confidence": round(confidence * 100.0, 2),
            "fake_probability": round(fused_fake_prob * 100.0, 2),
            "has_audio": has_audio,
            "modalities": {
                "visual": round(visual_fake_prob * 100.0, 2),
                "temporal": round(temporal_fake_prob * 100.0, 2),
                "frequency": round(freq_fake_prob * 100.0, 2),
                "audio": round(audio_fake_prob * 100.0, 2) if audio_fake_prob is not None else None,
            },
            "weights": weights,
            "gradcam_image": gradcam_uri,
        }

    def predict_combined(
        self,
        video_path: Union[str, Path],
        audio_path: Union[str, Path],
        num_frames: int = 10,
        auto_refine: bool = False,
    ) -> Dict[str, Any]:
        """Combined upload: fuses video visual/temporal/frequency with a separate audio file."""
        return self.predict_video(
            video_path=video_path,
            num_frames=num_frames,
            auto_refine=auto_refine,
            override_audio_path=audio_path,
        )
