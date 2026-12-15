from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.models.audio_model import AudioCNN
from app.services.audio_extractor import extract_mel_spectrogram

DATA_ROOT = BACKEND_DIR / "dataset_audio" / "for-2sec"
SAVE_PATH = BACKEND_DIR / "storage" / "models" / "audio_model.pth"


class FoRAudioDataset(Dataset):
    def __init__(self, split_dir: Path, max_per_class: int = 2500) -> None:
        self.samples: List[Tuple[Path, int]] = []
        for label_name, label_idx in [("real", 0), ("fake", 1)]:
            folder = split_dir / label_name
            if not folder.exists():
                continue
            files = sorted(folder.glob("*.wav"))
            random.Random(42).shuffle(files)
            for f in files[:max_per_class]:
                self.samples.append((f, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        wav_path, label = self.samples[idx]
        mel = extract_mel_spectrogram(wav_path)
        if mel is None:
            mel = torch.zeros((1, 64, 64), dtype=torch.float32)
        return mel, label


def train(epochs: int = 8, batch_size: int = 64, lr: float = 1e-3) -> None:
    train_dir = DATA_ROOT / "training"
    val_dir = DATA_ROOT / "validation"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at {train_dir}. Extract Fake-or-Real (for-2sec) into backend/dataset_audio/for-2sec/"
        )

    train_ds = FoRAudioDataset(train_dir, max_per_class=2500)
    val_ds = FoRAudioDataset(val_dir, max_per_class=600)
    print(f"Loaded {len(train_ds)} training clips and {len(val_ds)} validation clips.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = AudioCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += int((preds == y).sum().item())
                total += y.size(0)

        val_acc = 100.0 * correct / max(total, 1)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {total_loss / len(train_ds):.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best audio_model.pth ({best_acc:.2f}%)")


if __name__ == "__main__":
    train()