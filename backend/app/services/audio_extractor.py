from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Optional, Union

import librosa
import numpy as np
import torch

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

SAMPLE_RATE = 16000
DURATION_SEC = 2.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)
N_MELS = 64
TARGET_FRAMES = 64


def _get_ffmpeg_binary() -> Optional[str]:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    return None


def _load_waveform(media_path: Union[str, Path], sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """Load mono waveform from an audio file or extract the audio track from a video file."""
    path = Path(media_path)
    if path.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}:
        try:
            y, _ = librosa.load(str(path), sr=sr, mono=True)
            return y if y.size > 0 else None
        except Exception:
            return None

    ffmpeg_bin = _get_ffmpeg_binary()
    if ffmpeg_bin is not None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_wav_path = Path(tmp_wav.name)
        try:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "1",
                str(tmp_wav_path),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and tmp_wav_path.exists() and tmp_wav_path.stat().st_size > 44:
                y, _ = librosa.load(str(tmp_wav_path), sr=sr, mono=True)
                return y if y.size > 0 else None
        finally:
            tmp_wav_path.unlink(missing_ok=True)

    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        return y if y.size > 0 else None
    except Exception:
        return None


def extract_mel_spectrogram(media_path: Union[str, Path]) -> Optional[torch.Tensor]:
    """Return a normalized [1, 64, 64] Log-Mel Spectrogram tensor, or None if silent/no audio."""
    y = _load_waveform(media_path, sr=SAMPLE_RATE)
    if y is None or np.allclose(y, 0.0):
        return None

    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    else:
        y = y[:TARGET_SAMPLES]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    if log_mel.shape[1] < TARGET_FRAMES:
        log_mel = np.pad(log_mel, ((0, 0), (0, TARGET_FRAMES - log_mel.shape[1])), mode="constant")
    else:
        log_mel = log_mel[:, :TARGET_FRAMES]

    mean = float(log_mel.mean())
    std = float(log_mel.std()) + 1e-6
    norm_mel = (log_mel - mean) / std

    return torch.tensor(norm_mel, dtype=torch.float32).unsqueeze(0)