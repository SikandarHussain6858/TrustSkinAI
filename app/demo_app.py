"""TrustSkin AI — Guided Consumer Skin Screening App (CS320 Fall 2026, P08).

A calm, 3-step guided product experience:
  Screen 1 (Welcome)  -> Explains what TrustSkin AI does in 3 seconds
  Screen 2 (Photo)    -> Upload a photo or pick a real example case
  Screen 3 (Report)   -> Clear verdict, AI focus heatmap, plain-English meaning & Next Steps

Runs locally (with `checkpoints/`) and on Streamlit Community Cloud
(auto-downloads trained weights from Hugging Face Hub `sikandar6858/trustskin-ai-weights`
and uses bundled sample lesions & benchmarks in `backend/assets/`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.cm as cm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trustskin.data import DEFAULT_CLASS_NAMES, build_transforms
from trustskin.models import BaselineCNN, ResNet18MC
from trustskin.uncertainty import mutual_information, predictive_entropy
from trustskin.utils import get_device

HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "sikandar6858/trustskin-ai-weights")
SHORT_CODES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
MALIGNANT_INDICES = {0, 2}

ENSEMBLE_SPECS = [
    ("abl_r3s_resnet_sqrtw_aug_best.pt", 1.1405),
    ("r3s_seed43_best.pt", 1.2377),
    ("r3s_seed44_best.pt", 1.1245),
]
BASELINE_CKPT = "baseline_cnn_best.pt"

CLASS_INFO: dict[int, dict[str, str]] = {
    0: {
        "friendly": "Melanoma",
        "summary": (
            "A potentially serious form of skin cancer that starts in pigment-producing cells. "
            "Catching it early makes a major difference, so a dermatologist should examine it promptly."
        ),
    },
    1: {
        "friendly": "Common Mole (Nevus)",
        "summary": (
            "A very common, harmless pigmented spot on the skin. Most moles stay safe for life, "
            "though any new change in size, shape, or color is worth showing to a doctor."
        ),
    },
    2: {
        "friendly": "Basal Cell Carcinoma",
        "summary": (
            "A common, slow-growing skin cancer that rarely spreads to other parts of the body, "
            "but still needs to be evaluated and treated by a dermatologist."
        ),
    },
    3: {
        "friendly": "Sun-Damaged Spot (Actinic Keratosis)",
        "summary": (
            "A rough or scaly patch caused by years of sun exposure. "
            "A doctor can quickly check whether it should be monitored or treated."
        ),
    },
    4: {
        "friendly": "Benign Keratosis",
        "summary": (
            "A common, non-cancerous skin growth (such as a seborrheic keratosis or sun spot) "
            "that often appears naturally with age and is typically harmless."
        ),
    },
    5: {
        "friendly": "Dermatofibroma",
        "summary": (
            "A small, firm, harmless bump under the skin that often forms after a minor injury "
            "like an insect bite or small scratch."
        ),
    },
    6: {
        "friendly": "Vascular Lesion",
        "summary": (
            "A small red or purple spot made of tiny blood vessels near the surface of the skin "
            "(such as a cherry angioma). These are almost always harmless."
        ),
    },
}

SAMPLE_FRIENDLY_LABELS: dict[str, tuple[str, str]] = {
    "clear_nevus": ("Common Mole", "Clear harmless spot"),
    "malignant_melanoma": ("Dark Irregular Spot", "High-risk example"),
    "rare_dermatofibroma": ("Small Firm Bump", "Rare harmless spot"),
    "ambiguous_uncertain": ("Unclear Pattern", "Hard-to-read spot"),
    "difficult_melanoma_error": ("Borderline Case", "Ambiguous example"),
}

NEXT_STEPS: dict[str, list[str]] = {
    "benign": [
        "Keep an eye on the spot every few months for any change in size, shape, border, or color.",
        "Save a clear photo now so you can easily compare it in 3–6 months.",
        "If the spot ever starts itching, crusting, bleeding, or growing quickly, book a quick check with a doctor.",
    ],
    "risk": [
        "Schedule an in-person appointment with a dermatologist or doctor soon for a proper clinical exam.",
        "Bring this photo with you and note when you first noticed the spot or whether it has changed.",
        "Do not try to treat, scratch, or remove the spot at home.",
    ],
    "uncertain": [
        "Do not assume this spot is harmless — TrustSkin AI flagged it because its visual features overlap multiple conditions.",
        "Book an in-person skin check with a dermatologist who can inspect it with a medical dermatoscope.",
        "Avoid relying on automated apps for unclear, changing, or unusual skin spots.",
    ],
}

SENSITIVITY_PRESETS = {
    "Balanced (Recommended · 66%)": 0.66,
    "More Automated (58%)": 0.58,
    "Extra Cautious (75%)": 0.75,
}

# ------------------------------------------------------------------------------
# Page Config & Clean Consumer Health App CSS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="TrustSkin AI — Check a Skin Spot in 30 Seconds",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        max-width: 900px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
    }
    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0px;
    }

    /* Top app bar */
    .ts-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 0.9rem;
        margin-bottom: 1.4rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .ts-brand {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0F2942;
        letter-spacing: -0.02em;
    }
    .ts-brand span {
        color: #0D9488;
    }
    .ts-steps {
        display: flex;
        gap: 0.55rem;
        align-items: center;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .ts-step-pill {
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        background: #E2E8F0;
        color: #64748B;
    }
    .ts-step-pill.active {
        background: #0D9488;
        color: #FFFFFF;
    }
    .ts-step-pill.done {
        background: #CCFBF1;
        color: #0F766E;
    }

    /* Welcome hero */
    .ts-hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 1px solid #CCFBF1;
        border-radius: 20px;
        padding: 2.35rem 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 16px rgba(15, 41, 66, 0.05);
    }
    .ts-eyebrow {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }
    .ts-hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #0F2942;
        letter-spacing: -0.025em;
        line-height: 1.18;
        margin: 0 0 0.75rem 0;
    }
    .ts-hero-sub {
        font-size: 1.04rem;
        color: #475569;
        max-width: 600px;
        margin: 0 auto 0.25rem auto;
        line-height: 1.58;
    }

    /* Feature / How-it-works cards */
    .ts-how-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.15rem;
        height: 100%;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .ts-how-icon {
        font-size: 1.5rem;
        margin-bottom: 0.45rem;
    }
    .ts-how-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F2942;
        margin-bottom: 0.35rem;
    }
    .ts-how-desc {
        font-size: 0.87rem;
        color: #475569;
        line-height: 1.48;
    }

    /* Trust strip */
    .ts-trust-strip {
        text-align: center;
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 1.4rem;
        padding: 0.75rem 1rem;
        background: #F1F5F9;
        border-radius: 12px;
    }

    /* Screen headers */
    .ts-screen-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F2942;
        letter-spacing: -0.02em;
        margin: 0 0 0.3rem 0;
    }
    .ts-screen-sub {
        font-size: 0.96rem;
        color: #475569;
        margin: 0 0 1.2rem 0;
    }

    /* Verdict hero banner */
    .ts-verdict {
        border-radius: 18px;
        padding: 1.35rem 1.45rem;
        margin-bottom: 1.25rem;
        border-left: 6px solid;
    }
    .ts-verdict-green {
        background: #ECFDF5;
        border-color: #10B981;
        color: #065F46;
    }
    .ts-verdict-amber {
        background: #FFFBEB;
        border-color: #F59E0B;
        color: #92400E;
    }
    .ts-verdict-red {
        background: #FEF2F2;
        border-color: #EF4444;
        color: #991B1B;
    }
    .ts-verdict-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
    .ts-verdict-title {
        font-size: 1.48rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.22;
    }
    .ts-verdict-body {
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
    }

    /* White info cards */
    .ts-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .ts-card-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #0D9488;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.45rem;
    }
    .ts-conf-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.4rem;
    }
    .ts-conf-pct {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0F2942;
    }
    .ts-conf-tag {
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
    }
    .ts-bar-track {
        width: 100%;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .ts-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .ts-next-list {
        margin: 0.2rem 0 0 0;
        padding-left: 1.15rem;
        color: #1E293B;
        font-size: 0.92rem;
        line-height: 1.58;
    }
    .ts-next-list li {
        margin-bottom: 0.4rem;
    }
    .ts-next-list li:last-child {
        margin-bottom: 0;
    }

    /* Top 3 bars */
    .ts-prob-item {
        margin-bottom: 0.65rem;
    }
    .ts-prob-item:last-child {
        margin-bottom: 0;
    }
    .ts-prob-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.9rem;
        margin-bottom: 0.25rem;
        color: #1E293B;
    }
    .ts-risk-pill {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        background: #FEF3C7;
        color: #B45309;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
        margin-left: 0.4rem;
    }

    /* Sample cards */
    .ts-sample-name {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0F2942;
        text-align: center;
        margin-top: 0.35rem;
        margin-bottom: 0.1rem;
    }
    .ts-sample-sub {
        font-size: 0.74rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 0.4rem;
    }

    /* Disclaimer */
    .ts-disclaimer {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.48;
        margin-top: 1rem;
        margin-bottom: 0.85rem;
    }

    /* Cleaner buttons */
    div.stButton > button {
        border-radius: 12px;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"] {
        background-color: #0D9488;
        border-color: #0D9488;
        color: #FFFFFF;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0F766E;
        border-color: #0F766E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Model Loading, Inference & Grad-CAM Helpers
# ------------------------------------------------------------------------------
def _resolve_checkpoint(filename: str) -> Path | None:
    """Use local checkpoints/<filename> if present, otherwise download from HF Hub."""
    local_path = PROJECT_ROOT / "checkpoints" / filename
    if local_path.exists():
        return local_path
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename)
        return Path(downloaded)
    except Exception:
        return None


@st.cache_resource(show_spinner="Preparing TrustSkin AI screening engine...")
def load_ensemble_engine():
    """Load the 3-Seed Calibrated Deep Ensemble (pure-PyTorch fallback; no torchvision needed)."""
    device = get_device("auto")
    transform = build_transforms(
        image_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        augment=False,
    )
    members: list[tuple[ResNet18MC, float]] = []
    all_loaded = True
    for ckpt_name, temp in ENSEMBLE_SPECS:
        model = ResNet18MC(num_classes=7, dropout_p=0.3, pretrained=False).to(device)
        ckpt_file = _resolve_checkpoint(ckpt_name)
        if ckpt_file is not None and ckpt_file.exists():
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            all_loaded = False
        model.eval()
        members.append((model, temp))
    return members, transform, device, all_loaded


@st.cache_resource(show_spinner="Loading CS320 Baseline CNN...")
def load_baseline_model():
    """Lazy-load the CS320 scratch Baseline CNN only when opened inside Technical Details."""
    device = get_device("auto")
    model = BaselineCNN(in_channels=3, num_classes=7).to(device)
    ckpt_file = _resolve_checkpoint(BASELINE_CKPT)
    loaded = False
    if ckpt_file is not None and ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        loaded = True
    model.eval()
    return model, device, loaded


@st.cache_data
def load_example_photos() -> list[dict]:
    """Load the 5 bundled held-out dermoscopic example photos."""
    bundled_dir = PROJECT_ROOT / "backend" / "assets" / "samples"
    manifest_file = bundled_dir / "manifest.json"
    if not manifest_file.exists():
        return []
    with manifest_file.open("r", encoding="utf-8") as f:
        items = json.load(f)
    examples: list[dict] = []
    for it in items:
        img_path = bundled_dir / f"{it['id']}.jpg"
        if not img_path.exists():
            continue
        friendly_title, friendly_sub = SAMPLE_FRIENDLY_LABELS.get(
            it["id"], (it["title"], it["subtitle"])
        )
        examples.append(
            {
                "id": it["id"],
                "friendly_title": friendly_title,
                "friendly_sub": friendly_sub,
                "path": str(img_path),
                "test_index": it["test_index"],
                "true_label_idx": it["true_label_idx"],
                "true_name": it["true_name"],
            }
        )
    return examples


@st.cache_data
def load_benchmark_tables() -> dict[str, pd.DataFrame]:
    """Load benchmark tables from outputs/tables/ locally or backend/assets/benchmarks/ in cloud."""
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    bundled_json = PROJECT_ROOT / "backend" / "assets" / "benchmarks" / "benchmarks.json"
    result: dict[str, pd.DataFrame] = {}
    csv_map = {
        "ablation_ladder": "ablation_ladder.csv",
        "uncertainty_comparison": "uncertainty_method_comparison.csv",
    }
    for key, fname in csv_map.items():
        p = tables_dir / fname
        if p.exists():
            result[key] = pd.read_csv(p)
    if len(result) < len(csv_map) and bundled_json.exists():
        with bundled_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        for key in csv_map:
            if key not in result and key in payload:
                result[key] = pd.DataFrame(payload[key])
    return result


def compute_gradcam_overlay(
    model: ResNet18MC,
    rgb_image: Image.Image,
    x_tensor: torch.Tensor,
    target_class: int,
) -> Image.Image:
    """Compute Grad-CAM on backbone.layer4 of the primary R3s ResNet-18 and blend over the lesion."""
    model.eval()
    target_layer = model.backbone.layer4
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def _bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        x_grad = x_tensor.clone().detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x_grad)
        score = logits[0, target_class]
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    acts = activations[0][0]
    grads = gradients[0][0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0))
    cam_np = cam.cpu().numpy()
    cam_max = float(cam_np.max())
    if cam_max > 1e-8:
        cam_np = cam_np / cam_max

    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0
    heatmap_rgb = (cm.inferno(cam_norm)[..., :3] * 255.0).astype(np.uint8)

    orig_224 = np.asarray(rgb_image.resize((224, 224), Image.BILINEAR), dtype=np.float32)
    blended = np.clip(0.58 * orig_224 + 0.42 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def run_screening(image: Image.Image) -> dict:
    """Run the 3-Seed Calibrated Deep Ensemble + Grad-CAM on one RGB lesion photo."""
    t0 = time.perf_counter()
    members, transform, device, loaded = load_ensemble_engine()
    rgb = image.convert("RGB")
    x = transform(rgb).unsqueeze(0).to(device)

    member_probs = []
    member_preds = []
    with torch.no_grad():
        for model, temp in members:
            logits = model(x) / float(temp)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            member_probs.append(probs)
            member_preds.append(int(np.argmax(probs[0])))

    stack = np.stack(member_probs, axis=0)
    mean_probs = np.mean(stack, axis=0)[0]
    pred_idx = int(np.argmax(mean_probs))
    confidence = float(mean_probs[pred_idx])
    agreement_count = sum(1 for p in member_preds if p == pred_idx)

    gradcam_img = compute_gradcam_overlay(members[0][0], rgb, x, pred_idx)

    ranked = sorted(
        [
            {
                "idx": i,
                "code": SHORT_CODES[i],
                "clinical_name": DEFAULT_CLASS_NAMES[i],
                "friendly_name": CLASS_INFO[i]["friendly"],
                "prob": float(mean_probs[i]),
                "is_malignant": i in MALIGNANT_INDICES,
            }
            for i in range(7)
        ],
        key=lambda d: d["prob"],
        reverse=True,
    )

    return {
        "loaded": loaded,
        "pred_idx": pred_idx,
        "clinical_name": DEFAULT_CLASS_NAMES[pred_idx],
        "friendly_name": CLASS_INFO[pred_idx]["friendly"],
        "summary": CLASS_INFO[pred_idx]["summary"],
        "is_malignant": pred_idx in MALIGNANT_INDICES,
        "confidence": confidence,
        "agreement_count": agreement_count,
        "entropy": float(predictive_entropy(mean_probs)),
        "epistemic_mi": float(mutual_information(stack)[0]),
        "ranked": ranked,
        "gradcam_img": gradcam_img,
        "inference_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_baseline_comparison(image: Image.Image) -> dict:
    """Run the CS320 scratch Baseline CNN for viva comparison."""
    _, transform, _, _ = load_ensemble_engine()
    model, device, loaded = load_baseline_model()
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=-1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    return {
        "loaded": loaded,
        "pred_idx": pred_idx,
        "friendly_name": CLASS_INFO[pred_idx]["friendly"],
        "clinical_name": DEFAULT_CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "entropy": float(predictive_entropy(probs)),
    }


# ------------------------------------------------------------------------------
# Session State & Top Navigation Bar
# ------------------------------------------------------------------------------
if "screen" not in st.session_state:
    st.session_state["screen"] = "welcome"
if "conf_threshold" not in st.session_state:
    st.session_state["conf_threshold"] = 0.66
if "active_image_bytes" not in st.session_state:
    st.session_state["active_image_bytes"] = None
if "active_source_label" not in st.session_state:
    st.session_state["active_source_label"] = ""
if "active_ground_truth" not in st.session_state:
    st.session_state["active_ground_truth"] = None
if "active_test_index" not in st.session_state:
    st.session_state["active_test_index"] = None
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None


def _start_analysis(
    pil_image: Image.Image,
    source_label: str,
    ground_truth: str | None = None,
    test_index: int | None = None,
) -> None:
    """Store image, run 3-AI screening, and transition cleanly to the Report screen."""
    buf = BytesIO()
    pil_image.convert("RGB").save(buf, format="PNG")
    st.session_state["active_image_bytes"] = buf.getvalue()
    st.session_state["active_source_label"] = source_label
    st.session_state["active_ground_truth"] = ground_truth
    st.session_state["active_test_index"] = test_index
    with st.spinner("3 AI specialists are reviewing this skin photo..."):
        st.session_state["last_result"] = run_screening(pil_image)
    st.session_state["screen"] = "report"
    st.rerun()


def render_topbar(current_screen: str) -> None:
    step_order = {"welcome": 1, "upload": 2, "report": 3}
    cur = step_order.get(current_screen, 1)

    def _cls(step_num: int) -> str:
        if step_num == cur:
            return "ts-step-pill active"
        if step_num < cur:
            return "ts-step-pill done"
        return "ts-step-pill"

    st.markdown(
        f"""
        <div class="ts-topbar">
            <div class="ts-brand">🩺 TrustSkin <span>AI</span></div>
            <div class="ts-steps">
                <span class="{_cls(1)}">1. Start</span>
                <span class="{_cls(2)}">2. Add Photo</span>
                <span class="{_cls(3)}">3. Your Report</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


screen = st.session_state["screen"]
render_topbar(screen)


# ==============================================================================
# SCREEN 1: WELCOME (Understand the Product in 3 Seconds)
# ==============================================================================
if screen == "welcome":
    st.markdown(
        """
        <div class="ts-hero-card">
            <div class="ts-eyebrow">Smart Skin Screening · Free Prototype</div>
            <h1 class="ts-hero-title">Check a skin spot in 30 seconds.</h1>
            <p class="ts-hero-sub">
                Upload a close-up photo of a mole or skin spot. TrustSkin AI checks 7 common skin conditions —
                and honestly tells you when a photo is too unclear and needs a real dermatologist.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_l, cta_mid, cta_r = st.columns([1.2, 2.0, 1.2])
    with cta_mid:
        if st.button("Start Skin Check →", key="btn_start_check", type="primary", width="stretch"):
            st.session_state["screen"] = "upload"
            st.rerun()

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="ts-how-card">
                <div class="ts-how-icon">📷</div>
                <div class="ts-how-title">1. Share a Photo</div>
                <div class="ts-how-desc">
                    Upload a close-up skin photo from your device, or pick one of our 5 real example cases to try it out.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ts-how-card">
                <div class="ts-how-icon">🧠</div>
                <div class="ts-how-title">2. Triple-Check AI</div>
                <div class="ts-how-desc">
                    Instead of relying on one guess, three independent AI models review the photo together and check if they agree.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="ts-how-card">
                <div class="ts-how-icon">✅</div>
                <div class="ts-how-title">3. Clear Next Step</div>
                <div class="ts-how-desc">
                    Get a simple report telling you whether it looks harmless, needs a doctor's visit, or is too uncertain to call.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="ts-trust-strip">
            🔒 Photos are analyzed privately in memory and never stored ·
            🛡️ Built-in honesty check flags unclear spots ·
            🎓 Educational prototype (NUST SEECS CS320) — not a medical diagnosis
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# SCREEN 2: ADD PHOTO (Upload or Pick a Real Example)
# ==============================================================================
elif screen == "upload":
    nav_l, nav_r = st.columns([1.2, 5.0])
    with nav_l:
        if st.button("← Back", key="btn_back_home", width="stretch"):
            st.session_state["screen"] = "welcome"
            st.rerun()

    st.markdown('<div class="ts-screen-title">Add a photo of the skin spot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ts-screen-sub">Upload a clear, well-lit close-up (dermoscopic) photo — or click any real example below to see how TrustSkin AI works.</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload your skin spot photo (JPG, PNG, or TIFF)",
        type=["png", "jpg", "jpeg", "tiff"],
    )

    if uploaded_file is not None:
        up_img = Image.open(uploaded_file).convert("RGB")
        p_col, b_col = st.columns([1.0, 1.4], gap="large")
        with p_col:
            st.image(up_img, caption=f"Ready to check: {uploaded_file.name}", width="stretch")
        with b_col:
            st.markdown(
                """
                <div class="ts-card">
                    <div class="ts-card-label">Photo Ready</div>
                    <div style="font-size: 0.93rem; color: #334155; line-height: 1.5;">
                        Click the button below to run our 3-model skin screening check and generate your plain-English report.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Analyze This Photo →", key="btn_analyze_upload", type="primary", width="stretch"):
                _start_analysis(up_img, source_label=f"Your photo: {uploaded_file.name}")

    st.divider()
    st.markdown("**Don't have a photo handy? Try one of these real example cases:**")

    examples = load_example_photos()
    if examples:
        cols = st.columns(len(examples), gap="small")
        for col, ex in zip(cols, examples):
            with col:
                thumb = Image.open(ex["path"]).convert("RGB").resize((180, 180), Image.BILINEAR)
                st.image(thumb, width="stretch")
                st.markdown(
                    f'<div class="ts-sample-name">{ex["friendly_title"]}</div>'
                    f'<div class="ts-sample-sub">{ex["friendly_sub"]}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Check This →", key=f"ex_{ex['id']}", width="stretch"):
                    ex_img = Image.open(ex["path"]).convert("RGB")
                    _start_analysis(
                        ex_img,
                        source_label=f"Example photo: {ex['friendly_title']}",
                        ground_truth=ex["true_name"],
                        test_index=ex["test_index"],
                    )


# ==============================================================================
# SCREEN 3: YOUR PERSONAL SCREENING REPORT
# ==============================================================================
elif screen == "report":
    if st.session_state["last_result"] is None or st.session_state["active_image_bytes"] is None:
        st.session_state["screen"] = "upload"
        st.rerun()

    nav1, nav2, _ = st.columns([1.8, 1.3, 3.5])
    with nav1:
        if st.button("← Check Another Photo", key="btn_check_another", type="primary", width="stretch"):
            st.session_state["screen"] = "upload"
            st.rerun()
    with nav2:
        if st.button("Start Over", key="btn_start_over", width="stretch"):
            st.session_state["screen"] = "welcome"
            st.rerun()

    active_image = Image.open(BytesIO(st.session_state["active_image_bytes"])).convert("RGB")
    result = st.session_state["last_result"]
    conf_threshold = float(st.session_state["conf_threshold"])
    accepted = result["confidence"] >= conf_threshold
    is_malignant = result["is_malignant"]
    conf_pct = result["confidence"] * 100.0

    if not result["loaded"]:
        st.warning("Model weights could not be downloaded right now — showing preview mode.")

    # 1. Full-Width Hero Verdict Card
    if not accepted:
        verdict_key = "uncertain"
        verdict_cls = "ts-verdict ts-verdict-red"
        kicker = "🔴 Uncertain — Specialist Review Recommended"
        verdict_title = "Too Unclear for an Automated Result"
        verdict_body = (
            f"The closest match is <strong>{result['friendly_name']}</strong>, "
            "but this spot has overlapping visual features. Rather than guessing, TrustSkin AI recommends an in-person check with a dermatologist."
        )
        bar_color = "#EF4444"
        agreement_text = f"Low certainty ({result['agreement_count']}/3 AI checks agreed) — flagged for a doctor"
    elif is_malignant:
        verdict_key = "risk"
        verdict_cls = "ts-verdict ts-verdict-amber"
        kicker = "🟡 Attention Needed — See a Dermatologist"
        verdict_title = f"Possible {result['friendly_name']}"
        verdict_body = (
            "TrustSkin AI spotted visual patterns linked to a potentially serious skin condition. "
            "Please schedule a visit with a dermatologist for a proper medical exam."
        )
        bar_color = "#F59E0B"
        agreement_text = f"{result['agreement_count']}/3 AI checks agreed · Prompt medical check advised"
    else:
        verdict_key = "benign"
        verdict_cls = "ts-verdict ts-verdict-green"
        kicker = "🟢 Likely Harmless (Low Risk)"
        verdict_title = f"Looks Like a {result['friendly_name']}"
        verdict_body = (
            "All signs point to a typically harmless skin condition. "
            "As with any mole or skin spot, keep an eye on it for any future changes."
        )
        bar_color = "#10B981"
        agreement_text = f"{result['agreement_count']}/3 AI checks agreed · High confidence"

    st.markdown(
        f"""
        <div class="{verdict_cls}">
            <div class="ts-verdict-kicker">{kicker}</div>
            <div class="ts-verdict-title">{verdict_title}</div>
            <p class="ts-verdict-body">{verdict_body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Two-Column Report Body
    img_col, info_col = st.columns([1.0, 1.38], gap="large")

    with img_col:
        show_focus = st.toggle(
            "Highlight where the AI looked",
            value=False,
            help="Shows a heat overlay highlighting the skin regions that most influenced this report.",
        )
        display_img = result["gradcam_img"] if show_focus else active_image
        st.image(display_img, width="stretch")
        if show_focus:
            st.caption("🔍 **AI Focus View:** Brighter yellow/orange areas had the strongest influence on the result.")
        else:
            st.caption(st.session_state["active_source_label"])

    with info_col:
        # How sure is the AI?
        st.markdown(
            f"""
            <div class="ts-card">
                <div class="ts-card-label">How Sure Is the AI?</div>
                <div class="ts-conf-row">
                    <span class="ts-conf-pct">{conf_pct:.0f}%</span>
                    <span class="ts-conf-tag">{agreement_text}</span>
                </div>
                <div class="ts-bar-track">
                    <div class="ts-bar-fill" style="width: {min(100.0, max(3.0, conf_pct)):.1f}%; background: {bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # What this means
        st.markdown(
            f"""
            <div class="ts-card">
                <div class="ts-card-label">What Is a {result['friendly_name']}?</div>
                <div style="font-size: 0.93rem; color: #334155; line-height: 1.54;">
                    {result['summary']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Recommended Next Steps
        steps_li = "".join(f"<li>{step}</li>" for step in NEXT_STEPS[verdict_key])
        st.markdown(
            f"""
            <div class="ts-card">
                <div class="ts-card-label">What Should You Do Next?</div>
                <ul class="ts-next-list">{steps_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Other Possibilities Considered (Top 3)
    top3_parts = ['<div class="ts-card"><div class="ts-card-label">Top 3 Possibilities Considered</div>']
    for item in result["ranked"][:3]:
        pct = item["prob"] * 100.0
        pill = '<span class="ts-risk-pill">Needs Doctor Check</span>' if item["is_malignant"] else ""
        fill = "#F59E0B" if item["is_malignant"] else "#0D9488"
        top3_parts.append(
            f"""
            <div class="ts-prob-item">
                <div class="ts-prob-head">
                    <span><strong>{item['friendly_name']}</strong>{pill}</span>
                    <span style="font-weight: 700; color: #0F2942;">{pct:.1f}%</span>
                </div>
                <div class="ts-bar-track" style="height: 7px;">
                    <div class="ts-bar-fill" style="width: {min(100.0, max(1.5, pct)):.1f}%; background: {fill};"></div>
                </div>
            </div>
            """
        )
    top3_parts.append("</div>")
    st.markdown("".join(top3_parts), unsafe_allow_html=True)

    # 4. Educational Disclaimer
    st.markdown(
        """
        <div class="ts-disclaimer">
            <strong>Educational Prototype Only:</strong> TrustSkin AI is an academic deep-learning project
            (NUST SEECS CS320) demonstrating uncertainty-aware skin lesion screening.
            It is <strong>not</strong> a medical device and cannot diagnose skin cancer or replace a dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Collapsed-by-default CS320 Viva / Technical Details
    with st.expander("🔬 For CS320 Reviewers: Technical & Research Details", expanded=False):
        st.caption(
            "Engine: **3-Seed Calibrated ResNet-18 Deep Ensemble** (`R3s` square-root class weights + "
            "dermoscopy augmentation + per-member validation Temperature Scaling). "
            f"Weights hosted on Hugging Face Hub (`{HF_MODEL_REPO}`)."
        )

        preset_keys = list(SENSITIVITY_PRESETS.keys())
        current_idx = next(
            (i for i, k in enumerate(preset_keys) if abs(SENSITIVITY_PRESETS[k] - conf_threshold) < 1e-6),
            0,
        )
        chosen_preset = st.radio(
            "Referral Sensitivity Threshold",
            preset_keys,
            index=current_idx,
            horizontal=True,
        )
        if abs(SENSITIVITY_PRESETS[chosen_preset] - conf_threshold) > 1e-6:
            st.session_state["conf_threshold"] = SENSITIVITY_PRESETS[chosen_preset]
            st.rerun()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated Conf.", f"{result['confidence']:.1%}")
        m2.metric("Predictive Entropy", f"{result['entropy']:.3f} nats")
        m3.metric("Epistemic MI", f"{result['epistemic_mi']:.4f}")
        m4.metric("Inference Time", f"{result['inference_ms']:.0f} ms")

        gt = st.session_state.get("active_ground_truth")
        if gt is not None:
            match_txt = (
                "✅ Correct"
                if result["clinical_name"] == gt
                else ("🛡️ Misclassified — Caught by Referral" if not accepted else "❌ Misclassified")
            )
            st.info(
                f"**MedIMeta Held-Out Test Sample #{st.session_state['active_test_index']}** · "
                f"Ground Truth: **{gt}** · Ensemble Result: **{match_txt}**"
            )

        if st.checkbox("Compare this lesion with the CS320 Scratch Baseline CNN", value=False):
            base_res = run_baseline_comparison(active_image)
            b1, b2 = st.columns(2)
            with b1:
                st.markdown("**TrustSkin AI (3-Seed Deep Ensemble)**")
                st.write(
                    f"Prediction: `{result['clinical_name']}` ({result['confidence']:.1%}) · "
                    f"Decision: **{'ACCEPT' if accepted else 'REFER'}**"
                )
            with b2:
                st.markdown("**CS320 Reference Baseline CNN (Scratch)**")
                base_acc = base_res["confidence"] >= conf_threshold
                st.write(
                    f"Prediction: `{base_res['clinical_name']}` ({base_res['confidence']:.1%}) · "
                    f"Decision: **{'ACCEPT' if base_acc else 'REFER'}**"
                )

        bench_tables = load_benchmark_tables()
        if "ablation_ladder" in bench_tables:
            st.markdown("**Held-Out Test Benchmark (`n = 1,512`, MedIMeta `derm`)**")
            st.dataframe(bench_tables["ablation_ladder"], width="stretch", hide_index=True)

        st.caption(
            "**Team (NUST SEECS BSAI-2k24 · CS320 P08):** "
            "Alap Gohar (502082) · Muhammad Sikandar Hussain (502808) · Shaheer Muzaffar Khan (509535)"
        )
