"""FastAPI REST API for TrustSkin AI (Hugging Face Spaces Docker & Local Dev)."""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .inference import TrustSkinEngine
from .schemas import HealthResponse, PredictResponse, SampleLesion

BACKEND_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BACKEND_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
BENCHMARKS_FILE = ASSETS_DIR / "benchmarks" / "benchmarks.json"

app = FastAPI(
    title="TrustSkin AI Inference API",
    description=(
        "CS320 Fall 2026 (Project P08) — Reliable 7-Class Dermoscopic Skin Lesion Classification "
        "using a 3-Seed Calibrated Deep Ensemble, CS320 Reference Baseline CNN, and Grad-CAM."
    ),
    version="1.0.0",
)

allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,*")
allowed_origins = [o.strip() for o in allowed_origins_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if SAMPLES_DIR.exists():
    app.mount("/static/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

_engine: TrustSkinEngine | None = None


def get_engine() -> TrustSkinEngine:
    global _engine
    if _engine is None:
        _engine = TrustSkinEngine()
    return _engine


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    return {
        "service": "TrustSkin AI Inference API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    eng = get_engine()
    return HealthResponse(
        status="ok",
        device=str(eng.device),
        ensemble_loaded=eng.ensemble_loaded,
        baseline_loaded=eng.baseline_loaded,
        models_ready=eng.ensemble_loaded and eng.baseline_loaded,
        hf_model_repo=eng.hf_model_repo,
    )


@app.get("/api/v1/samples", response_model=list[SampleLesion], tags=["assets"])
def list_samples() -> list[SampleLesion]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/benchmarks", tags=["benchmarks"])
def get_benchmarks() -> dict:
    if not BENCHMARKS_FILE.exists():
        raise HTTPException(status_code=404, detail="Benchmark JSON not found.")
    with BENCHMARKS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    compare_baseline: bool = Form(default=True),
    include_gradcam: bool = Form(default=True),
) -> PredictResponse:
    """Run calibrated 3-Seed Deep Ensemble (+ optional Baseline CNN & Grad-CAM) on an image or sample_id."""
    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either an uploaded `file` or a `sample_id`.")

    if sample_id:
        sample_path = SAMPLES_DIR / f"{sample_id}.jpg"
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
        image = Image.open(sample_path).convert("RGB")
    else:
        assert file is not None
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            image = Image.open(BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    eng = get_engine()
    result = eng.predict(
        image=image,
        compare_baseline=compare_baseline,
        include_gradcam=include_gradcam,
    )
    return PredictResponse(**result)
