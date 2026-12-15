from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple, Union

from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

# Canonical class mapping: 0 = REAL, 1 = FAKE
CLASS_TO_IDX: dict[str, int] = {"real": 0, "fake": 1}
IDX_TO_CLASS: dict[int, str] = {0: "REAL", 1: "FAKE"}

INPUT_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_train_transform() -> Callable[[Image.Image], torch.Tensor]:
    """Return 224x224 training preprocessing with face-safe data augmentation."""
    return transforms.Compose(
        [
            transforms.Resize(INPUT_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform() -> Callable[[Image.Image], torch.Tensor]:
    """Return deterministic 224x224 preprocessing for validation and inference."""
    return transforms.Compose(
        [
            transforms.Resize(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_image(image: Union[str, Path, Image.Image]) -> torch.Tensor:
    """Load/convert a PIL image or path into a [1, 3, 224, 224] tensor."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as img:
            pil_image = img.convert("RGB")
    else:
        pil_image = image.convert("RGB")

    tensor = get_eval_transform()(pil_image)
    return tensor.unsqueeze(0)


class VisualCNN(nn.Module):
    """ResNet18-based Visual CNN branch for deepfake detection.

    Input shape:  [B, 3, 224, 224]
    Output shape: [B, 2] raw two-class logits (0 = REAL, 1 = FAKE)
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 2),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, 2)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final ResNet18 residual block for Grad-CAM visualization."""
        return self.backbone.layer4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities [P(REAL), P(FAKE)] of shape [B, 2]."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    @torch.inference_mode()
    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run inference and return logits, class probabilities, and predicted labels."""
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        return {
            "logits": logits,
            "probabilities": probs,
            "predictions": preds,
            "fake_probability": probs[:, 1],
        }


VisualResNet18 = VisualCNN


def load_visual_model(
    weights_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dropout: float = 0.2,
) -> VisualCNN:
    """Instantiate VisualCNN and load saved weights for inference."""
    device = torch.device(device)
    model = VisualCNN(pretrained=False, dropout=dropout).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
