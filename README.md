# Multi-Modal Deepfake Forensics API

An end-to-end **Multi-Modal Deepfake & Media Authenticity Detection** backend powered by **FastAPI** and **PyTorch**. The system evaluates images, videos, standalone audio tracks, and combined audio-video uploads through a four-modality deep learning ensemble with automated quality gating, blur refinement, and **Grad-CAM** visual explainability.

---

## Core Architecture & Models

| Modality | Architecture | Input Representation | Forensic Focus |
| :--- | :--- | :--- | :--- |
| **Visual Spatial** (`visual_model.pth`) | ResNet18 CNN | $224 \times 224$ RGB facial crops | Blending boundaries, skin texture anomalies, lighting mismatches, and Grad-CAM heatmaps |
| **Temporal Dynamics** (`temporal_model.pth`) | CNN + GRU Sequence Model | Sequential facial frame tensors | Inter-frame jitter, unnatural blinking, and lip-sync motion inconsistencies |
| **Frequency Artifacts** (`frequency_model.pth`) | 2D-FFT Spectral CNN | 2D Fast Fourier Transform magnitude spectra | High-frequency GAN/diffusion upsampling grid artifacts |
| **Audio Forensics** (`audio_model.pth`) | Log-Mel Spectrogram CNN | $64 \times 64$ normalized Log-Mel spectrograms (16 kHz) | Synthetic voice cloning, vocoder phase/spectral artifacts |

### Dynamic Ensemble Fusion Weights
* **Image Only:** `75%` Visual + `25%` Frequency
* **Video Only (with Audio) / Combined:** `45%` Visual + `20%` Temporal + `15%` Frequency + `20%` Audio
* **Video Only (Silent Fallback):** `55%` Visual + `25%` Temporal + `20%` Frequency
* **Audio Only:** `100%` Audio

---

## API Endpoints

Interactive documentation and live file upload testing are built in via Swagger UI at **`/docs`**.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health and service status check |
| `GET` | `/api/rules` | Returns supported file extensions, size limits, and clarity thresholds |
| `POST` | `/api/detect/image` | Analyzes a single image (Visual + Frequency + Grad-CAM) |
| `POST` | `/api/detect/video` | Analyzes a video file (4-way fusion with audio, or 3-way silent fallback) |
| `POST` | `/api/detect/audio` | Analyzes a standalone audio file using the Log-Mel CNN |
| `POST` | `/api/detect/combined` | Fuses a video file and a separate audio file in a single request |

---

## Quality Guard & Auto-Refinement Rules

All uploads pass through `app/quality_guard.py` before inference:

| Modality | Allowed Formats | Max Size | Min Resolution / Duration | Clarity & Refinement Policy |
| :--- | :--- | :--- | :--- | :--- |
| **Image** | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` | 15 MB | $\ge 224 \times 224$ px | Laplacian sharpness $\ge 100$ accepted; $40\text{–}99$ auto-refined (LAB CLAHE + Unsharp Mask); $< 40$ or no face rejected (`HTTP 422`) |
| **Video** | `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` | 100 MB | $\ge 480 \times 360$ px | Avg. sharpness $\ge 90$ accepted; $35\text{–}89$ auto-refined; $< 35$ or no faces rejected (`HTTP 422`) |
| **Audio** | `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac` | 25 MB | $1.5\text{s} - 60\text{s}$ | Requires audible speech ($\text{RMS} \ge 0.003$) and $\text{SNR} \ge 6.0\text{ dB}$; silent/noisy clips rejected (`HTTP 422`) |

* Files exceeding size or duration limits are aborted immediately during streaming with **`HTTP 413 Payload Too Large`**.

---

## Project Structure

```text
final-year-project.ai/
├── backend/
│   ├── app/
│   │   ├── models/          # ResNet18, CNN+GRU, 2D-FFT, and Log-Mel model definitions
│   │   ├── routes/          # FastAPI endpoints (/api/detect/*, /api/rules)
│   │   ├── services/        # Fusion engine, face/audio extractors, Grad-CAM
│   │   ├── quality_guard.py # Size validation, sharpness/SNR checks, CLAHE refinement
│   │   └── main.py          # FastAPI application entrypoint
│   ├── storage/models/      # Trained .pth model checkpoints (tracked via Git LFS)
│   ├── training/            # Dataset preparation and model training scripts
│   └── requirements.txt
├── .gitattributes
└── .gitignore
