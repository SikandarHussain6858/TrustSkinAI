"""Automated FastAPI endpoint tests for TrustSkin AI backend."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "ensemble_loaded" in body


def test_samples_and_benchmarks_endpoints() -> None:
    s_resp = client.get("/api/v1/samples")
    assert s_resp.status_code == 200
    samples = s_resp.json()
    assert len(samples) == 5
    assert samples[0]["id"] == "clear_nevus"

    b_resp = client.get("/api/v1/benchmarks")
    assert b_resp.status_code == 200
    bench = b_resp.json()
    assert len(bench["ablation_ladder"]) == 5
    assert len(bench["uncertainty_comparison"]) == 3


def test_predict_sample_and_upload_with_gradcam() -> None:
    # 1. Predict by curated sample_id
    resp = client.post(
        "/api/v1/predict",
        data={"sample_id": "malignant_melanoma", "compare_baseline": "true", "include_gradcam": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["ensemble"]["probabilities"]) == 7
    assert data["baseline"] is not None
    assert data["gradcam_overlay_base64"].startswith("data:image/png;base64,")
    assert 0.0 <= data["ensemble"]["confidence"] <= 1.0

    # 2. Predict by uploaded RGB PNG
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(190, 120, 130)).save(buf, format="PNG")
    buf.seek(0)
    up_resp = client.post(
        "/api/v1/predict",
        files={"file": ("synthetic.png", buf, "image/png")},
        data={"compare_baseline": "false", "include_gradcam": "false"},
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    assert up_data["baseline"] is None
    assert up_data["gradcam_overlay_base64"] is None
