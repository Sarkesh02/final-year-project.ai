from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

CLASS_TO_IDX: dict[str, int] = {"real": 0, "fake": 1}
IDX_TO_CLASS: dict[int, str] = {0: "REAL", 1: "FAKE"}
INPUT_SIZE: tuple[int, int] = (224, 224)


def compute_fft_spectrum(image: Union[str, Path, Image.Image]) -> torch.Tensor:
    """Convert an RGB/grayscale face image into a normalized [1, 224, 224] log-magnitude 2D FFT map."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as img:
            gray = img.convert("L").resize(INPUT_SIZE)
    else:
        gray = image.convert("L").resize(INPUT_SIZE)

    arr = np.asarray(gray, dtype=np.float32) / 255.0
    fft = np.fft.fft2(arr)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    # Per-image standardization so spectrum energy is scale-invariant
    mean = float(magnitude.mean())
    std = float(magnitude.std()) + 1e-6
    norm_spectrum = (magnitude - mean) / std

    return torch.from_numpy(norm_spectrum).unsqueeze(0).float()


class FrequencyCNN(nn.Module):
    """Lightweight 2D-FFT Frequency Artifact CNN for deepfake detection.

    Input shape:  [B, 1, 224, 224]
    Output shape: [B, 2] raw logits (0 = REAL, 1 = FAKE)
    """

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112x112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56x56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28x28

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)


def load_frequency_model(
    weights_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dropout: float = 0.3,
) -> FrequencyCNN:
    device = torch.device(device)
    model = FrequencyCNN(dropout=dropout).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model