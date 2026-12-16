from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import detection

app = FastAPI(
    title="Multi-Modal Deepfake Forensics API",
    description="Supports Image-Only, Video-Only, Audio-Only, and Combined Audio+Video detection with quality gating and automatic blur refinement.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detection.router)


@app.get("/")
def root():
    return {
        "status": "online",
        "docs_url": "/docs",
        "rules_url": "/api/rules",
    }
