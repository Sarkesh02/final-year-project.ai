from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Tuple

# Ensure `app.*` imports resolve whether executed from workspace root or `backend/`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def verify_torch_environment() -> Tuple[object, object]:
    """Verify PyTorch and TorchVision are installed and compatible."""
    try:
        import torch
        import torchvision
        from torchvision.datasets import ImageFolder
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and TorchVision are required to train the Visual CNN. "
            "Install compatible versions with: pip install torch torchvision"
        ) from exc

    # Sanity-check core APIs used by VisualCNN and training.
    if not hasattr(resnet18, "__call__") or ResNet18_Weights is None or ImageFolder is None:
        raise RuntimeError(
            f"Incompatible torch ({torch.__version__}) / torchvision ({torchvision.__version__}) installation."
        )

    return torch, torchvision


torch, torchvision = verify_torch_environment()

import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import datasets  # noqa: E402
from torchvision.datasets.folder import IMG_EXTENSIONS  # noqa: E402

from app.models.visual_model import (  # noqa: E402
    CLASS_TO_IDX,
    VisualCNN,
    get_eval_transform,
    get_train_transform,
)


class DeepfakeImageFolder(datasets.ImageFolder):
    """PyTorch ImageFolder enforcing 0 = REAL and 1 = FAKE regardless of alphabetical order."""

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        classes = ["real", "fake"]
        dir_path = Path(directory)
        for cls in classes:
            if not (dir_path / cls).is_dir():
                raise FileNotFoundError(
                    f"Missing class directory '{dir_path / cls}'. "
                    "Each dataset split must contain 'real/' and 'fake/' folders."
                )
        return classes, dict(CLASS_TO_IDX)


def _count_valid_images(folder: Path) -> int:
    valid_exts = {ext.lower() for ext in IMG_EXTENSIONS}
    return sum(
        1
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in valid_exts
    )


def validate_dataset_directories(dataset_dir: Path) -> dict[str, dict[str, int]]:
    """Verify train/val real/fake directories exist and are non-empty."""
    counts: dict[str, dict[str, int]] = {}
    empty_or_missing: list[str] = []

    for split in ("train", "val"):
        split_dir = dataset_dir / split
        counts[split] = {}
        for cls in ("real", "fake"):
            cls_dir = split_dir / cls
            if not cls_dir.is_dir():
                empty_or_missing.append(f"{cls_dir} (directory missing)")
                counts[split][cls] = 0
                continue

            num_images = _count_valid_images(cls_dir)
            counts[split][cls] = num_images
            if num_images == 0:
                empty_or_missing.append(f"{cls_dir} (0 image files found)")

    if empty_or_missing:
        details = "\n  - ".join(empty_or_missing)
        supported = ", ".join(sorted(IMG_EXTENSIONS))
        raise ValueError(
            "Dataset is not ready for training. The following folders are missing or empty:\n"
            f"  - {details}\n"
            f"Please populate train/real, train/fake, val/real, and val/fake with images ({supported}) "
            "before running training."
        )

    return counts


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    """Run one training or validation epoch and return (average_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device, dtype=torch.long)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            preds = torch.argmax(logits, dim=1)
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def train(
    dataset_dir: Path,
    output_path: Path,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    num_workers: int = 0,
    pretrained: bool = True,
) -> None:
    if epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {epochs}.")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__} | TorchVision {torchvision.__version__}")
    print(f"Using device: {device}")

    counts = validate_dataset_directories(dataset_dir)
    print(
        f"Train images -> real: {counts['train']['real']}, fake: {counts['train']['fake']}"
    )
    print(
        f"Val images   -> real: {counts['val']['real']}, fake: {counts['val']['fake']}"
    )

    train_dataset = DeepfakeImageFolder(
        root=dataset_dir / "train",
        transform=get_train_transform(),
    )
    val_dataset = DeepfakeImageFolder(
        root=dataset_dir / "val",
        transform=get_eval_transform(),
    )
    assert train_dataset.class_to_idx == CLASS_TO_IDX, train_dataset.class_to_idx
    assert val_dataset.class_to_idx == CLASS_TO_IDX, val_dataset.class_to_idx
    print(f"Class mapping verified: {train_dataset.class_to_idx} (0 = REAL, 1 = FAKE)")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = VisualCNN(pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Loss: {train_loss:.4f} | Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%"
        )

        improved = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path)
            print(f"  -> Saved best model to {output_path}")

    print(
        f"Training complete. Best Val Acc: {best_val_acc * 100:.2f}% "
        f"(Val Loss: {best_val_loss:.4f})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResNet18 Visual CNN for deepfake detection."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=BACKEND_DIR / "storage" / "dataset",
        help="Dataset root containing train/ and val/ (default: backend/storage/dataset).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BACKEND_DIR / "storage" / "models" / "visual_model.pth",
        help="Path to save trained weights (default: backend/storage/models/visual_model.pth).",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize ResNet18 without downloading ImageNet pretrained weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = (
        args.dataset_dir if args.dataset_dir.is_absolute() else Path.cwd() / args.dataset_dir
    )
    output_path = (
        args.output_path if args.output_path.is_absolute() else Path.cwd() / args.output_path
    )
    train(
        dataset_dir=dataset_dir,
        output_path=output_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
