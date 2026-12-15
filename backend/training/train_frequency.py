from __future__ import annotations

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS

from app.models.frequency_model import (
    CLASS_TO_IDX,
    FrequencyCNN,
    compute_fft_spectrum,
)


class FrequencyFaceDataset(Dataset):
    """Loads cropped face images and computes 2D-FFT spectra on the fly."""

    def __init__(self, split_dir: Path) -> None:
        self.samples: list[tuple[Path, int]] = []
        valid_exts = {ext.lower() for ext in IMG_EXTENSIONS}

        for cls_name, label in CLASS_TO_IDX.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Missing directory: {cls_dir}")
            for path in sorted(cls_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in valid_exts:
                    self.samples.append((path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            spectrum = compute_fft_spectrum(img)
        return spectrum, label


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for spectra, labels in loader:
            spectra = spectra.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(spectra)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(1, total), correct / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Frequency CNN on 2D-FFT spectra.")
    parser.add_argument("--dataset-dir", type=Path, default=BACKEND_DIR / "storage" / "dataset")
    parser.add_argument("--output-path", type=Path, default=BACKEND_DIR / "storage" / "models" / "frequency_model.pth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = FrequencyFaceDataset(args.dataset_dir / "train")
    val_ds = FrequencyFaceDataset(args.dataset_dir / "val")
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = FrequencyCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Loss: {train_loss:.4f} | Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%"
        )

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.output_path)
            print(f"  -> Saved best model to {args.output_path}")

    print(f"Training complete. Best Val Acc: {best_val_acc * 100:.2f}% (Val Loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()