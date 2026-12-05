"""Pydantic response and request schemas for the TrustSkin AI REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    class_idx: int
    code: str
    name: str
    probability: float
    is_malignant: bool


class ModelPrediction(BaseModel):
    model_name: str
    pred_idx: int
    pred_code: str
    pred_name: str
    is_malignant: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    entropy: float = Field(..., ge=0.0)
    epistemic_mi: float = Field(..., ge=0.0)
    probabilities: list[ClassProbability]


class PredictResponse(BaseModel):
    ensemble: ModelPrediction
    baseline: ModelPrediction | None = None
    gradcam_overlay_base64: str | None = None
    original_preview_base64: str | None = None
    inference_ms: float
    weights_loaded: bool
    disclaimer: str = (
        "Educational deep-learning research prototype (CS320 P08). "
        "Not validated or intended for clinical diagnosis or patient care."
    )


class HealthResponse(BaseModel):
    status: str
    device: str
    ensemble_loaded: bool
    baseline_loaded: bool
    models_ready: bool
    hf_model_repo: str | None = None


class SampleLesion(BaseModel):
    id: str
    title: str
    subtitle: str
    test_index: int
    true_label_idx: int
    true_code: str
    true_name: str
    image_url: str
