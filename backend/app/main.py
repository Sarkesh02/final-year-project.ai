from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.detection import router as detection_router

app = FastAPI(
    title="Multi-Modal Deepfake Detection API",
    description="Combines Visual (ResNet18), Frequency (2D-FFT CNN), and Temporal (Bi-GRU) models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detection_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "models": "visual, frequency, temporal"}