from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

CLASS_TO_IDX: dict[str, int] = {"real": 0, "fake": 1}
IDX_TO_CLASS: dict[int, str] = {0: "REAL", 1: "FAKE"}


class TemporalDetector(nn.Module):
    """Frozen ResNet18 spatial encoder + Bidirectional GRU for frame-sequence consistency.

    Input shape:  [B, T, 3, 224, 224] (T ordered face frames from one video)
    Output shape: [B, 2] raw logits (0 = REAL, 1 = FAKE)
    """

    def __init__(
        self,
        pretrained: bool = True,
        hidden_size: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()

        # Freeze spatial backbone so CPU training focuses purely on temporal dynamics
        for param in backbone.parameters():
            param.requires_grad = False

        self.encoder = backbone
        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size * 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        with torch.no_grad():
            feats = self.encoder(x.view(b * t, c, h, w))  # [B*T, 512]
        feats = feats.view(b, t, -1)  # [B, T, 512]
        out, _ = self.gru(feats)      # [B, T, 256]
        pooled = out.mean(dim=1)      # [B, 256]
        return self.classifier(pooled)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)


def load_temporal_model(
    weights_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dropout: float = 0.3,
) -> TemporalDetector:
    device = torch.device(device)
    model = TemporalDetector(pretrained=False, dropout=dropout).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model