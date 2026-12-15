from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image
import torch

from app.models.audio_model import load_audio_model
from app.models.frequency_model import compute_fft_spectrum, load_frequency_model
from app.models.temporal_model import load_temporal_model
from app.models.visual_model import get_eval_transform, load_visual_model
from app.services.audio_extractor import extract_mel_spectrogram
from app.services.gradcam import generate_gradcam_base64
from app.services.video_extractor import extract_face_crops

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "storage" / "models"


class MultiModalDeepfakeDetector:
    """4-modality ensemble (Visual + Temporal + Frequency + Audio) with Grad-CAM explainability."""

    def __init__(self, device: Optional[Union[str, torch.device]] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.eval_transform = get_eval_transform()

        self.visual_model = load_visual_model(MODELS_DIR / "visual_model.pth", device=self.device)
        self.temporal_model = load_temporal_model(MODELS_DIR / "temporal_model.pth", device=self.device)
        self.frequency_model = load_frequency_model(MODELS_DIR / "frequency_model.pth", device=self.device)
        self.audio_model = load_audio_model(MODELS_DIR / "audio_model.pth", device=self.device)

    def predict_video(self, video_path: Union[str, Path], num_frames: int = 10) -> Dict[str, Any]:
        video_path = Path(video_path)
        faces: List[Image.Image] = extract_face_crops(video_path, num_frames=num_frames)
        if not faces:
            raise ValueError("No faces detected in the uploaded video.")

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

            # 4. Audio Mel-Spectrogram CNN (when an audio track exists)
            mel_tensor = extract_mel_spectrogram(video_path)
            has_audio = mel_tensor is not None
            audio_fake_prob: Optional[float] = None
            if has_audio:
                mel_batch = mel_tensor.unsqueeze(0).to(self.device)
                audio_fake_prob = float(self.audio_model.predict_proba(mel_batch)[0, 1].item())

        # Weighted fusion (4-way with audio, 3-way fallback for silent videos)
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

        # Grad-CAM requires gradients enabled
        gradcam_uri = generate_gradcam_base64(
            model=self.visual_model,
            face_image=faces[most_suspicious_idx],
            device=self.device,
        )

        return {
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