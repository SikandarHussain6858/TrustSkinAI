"""TrustSkin AI — Product-First Skin Lesion Screening App (CS320 Fall 2026, P08).

Runs both locally (with `checkpoints/`) and on Streamlit Community Cloud
(auto-downloads trained weights from Hugging Face Hub `sikandar6858/trustskin-ai-weights`
and uses the bundled sample lesions & benchmark JSON in `backend/assets/`).

Run locally with:
    python -m streamlit run app/demo_app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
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

# Everyday human-friendly names & plain-English explanations for all 7 dermoscopy classes
CLASS_INFO: dict[int, dict[str, str]] = {
    0: {
        "friendly": "Melanoma",
        "tag": "High Risk",
        "summary": (
            "A potentially serious form of skin cancer that develops in pigment-producing cells. "
            "Early evaluation by a dermatologist is strongly recommended."
        ),
    },
    1: {
        "friendly": "Common Mole (Nevus)",
        "tag": "Usually Harmless",
        "summary": (
            "A very common, non-cancerous pigmented spot on the skin. "
            "Most moles are harmless, though any sudden change in size, shape, or color should be checked."
        ),
    },
    2: {
        "friendly": "Basal Cell Carcinoma",
        "tag": "Needs Medical Check",
        "summary": (
            "A common, slow-growing type of skin cancer that rarely spreads but should be "
            "evaluated and treated by a dermatologist."
        ),
    },
    3: {
        "friendly": "Sun-Damaged Spot (Actinic Keratosis)",
        "tag": "Monitor Closely",
        "summary": (
            "A rough, scaly patch caused by long-term sun exposure. "
            "While often pre-cancerous, a doctor can easily assess whether treatment is needed."
        ),
    },
    4: {
        "friendly": "Benign Keratosis",
        "tag": "Usually Harmless",
        "summary": (
            "A common, non-cancerous skin growth (such as a seborrheic keratosis or sun spot) "
            "that often appears with age and does not require urgent treatment."
        ),
    },
    5: {
        "friendly": "Dermatofibroma",
        "tag": "Usually Harmless",
        "summary": (
            "A small, firm, harmless skin bump that frequently develops after a minor skin injury "
            "like an insect bite."
        ),
    },
    6: {
        "friendly": "Vascular Lesion",
        "tag": "Usually Harmless",
        "summary": (
            "A small red or purple spot formed by tiny blood vessels near the skin surface, "
            "such as a cherry angioma. These are typically benign."
        ),
    },
}

# Friendly labels for the 5 bundled example skin photos
SAMPLE_FRIENDLY_LABELS: dict[str, tuple[str, str]] = {
    "clear_nevus": ("Common Mole", "Clear benign example"),
    "malignant_melanoma": ("Dark Irregular Spot", "High-risk example"),
    "rare_dermatofibroma": ("Small Firm Bump", "Rare benign example"),
    "ambiguous_uncertain": ("Unclear Pattern", "Ambiguous example"),
    "difficult_melanoma_error": ("Borderline Case", "Hard-to-read example"),
}

SENSITIVITY_PRESETS = {
    "Balanced (Recommended · 66%)": 0.66,
    "More Automated (58%)": 0.58,
    "Extra Cautious (75%)": 0.75,
}

# ------------------------------------------------------------------------------
# Page Config & Custom Product CSS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="TrustSkin AI — Smart Skin Lesion Screening",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Clean product canvas & typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        max-width: 960px !important;
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
    }
    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0px;
    }

    /* Brand hero */
    .ts-hero {
        text-align: center;
        margin-bottom: 1.75rem;
    }
    .ts-badge {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .ts-title {
        font-size: 2.15rem;
        font-weight: 800;
        color: #0F2942;
        letter-spacing: -0.02em;
        margin: 0 0 0.45rem 0;
        line-height: 1.2;
    }
    .ts-subtitle {
        font-size: 1.02rem;
        color: #475569;
        max-width: 620px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* Section labels */
    .ts-step-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0D9488;
        margin-bottom: 0.25rem;
    }
    .ts-section-heading {
        font-size: 1.22rem;
        font-weight: 700;
        color: #0F2942;
        margin: 0 0 0.85rem 0;
    }

    /* Verdict banners */
    .ts-verdict {
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
        border-left: 5px solid;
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
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.85;
        margin-bottom: 0.25rem;
    }
    .ts-verdict-title {
        font-size: 1.32rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }
    .ts-verdict-body {
        font-size: 0.94rem;
        margin: 0;
        line-height: 1.48;
    }

    /* Confidence bar */
    .ts-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .ts-card-label {
        font-size: 0.8rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .ts-conf-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.4rem;
    }
    .ts-conf-pct {
        font-size: 1.25rem;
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

    /* Top 3 possibilities */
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
        vertical-align: middle;
    }

    /* Sample thumbnail captions & buttons */
    .ts-sample-name {
        font-size: 0.84rem;
        font-weight: 700;
        color: #0F2942;
        text-align: center;
        margin-top: 0.35rem;
        margin-bottom: 0.1rem;
    }
    .ts-sample-sub {
        font-size: 0.72rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 0.35rem;
    }

    /* Disclaimer */
    .ts-disclaimer {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        font-size: 0.83rem;
        color: #475569;
        line-height: 1.48;
        margin-top: 1.4rem;
        margin-bottom: 0.85rem;
    }

    /* Make Streamlit buttons cleaner */
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 0.35rem 0.6rem;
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


@st.cache_resource(show_spinner="Loading TrustSkin AI screening engine...")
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


@st.cache_resource(show_spinner="Loading CS320 Baseline CNN for comparison...")
def load_baseline_model():
    """Lazy-load the CS320 scratch Baseline CNN only when requested inside Technical Details."""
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


def run_screening(image: Image.Image, include_gradcam: bool = False) -> dict:
    """Run the 3-Seed Calibrated Deep Ensemble on one RGB lesion photo."""
    t0 = time.perf_counter()
    members, transform, device, loaded = load_ensemble_engine()
    rgb = image.convert("RGB")
    x = transform(rgb).unsqueeze(0).to(device)

    member_probs = []
    with torch.no_grad():
        for model, temp in members:
            logits = model(x) / float(temp)
            member_probs.append(F.softmax(logits, dim=-1).cpu().numpy())

    stack = np.stack(member_probs, axis=0)
    mean_probs = np.mean(stack, axis=0)[0]
    pred_idx = int(np.argmax(mean_probs))
    confidence = float(mean_probs[pred_idx])

    gradcam_img = None
    if include_gradcam:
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
# Brand Header
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="ts-hero">
        <div class="ts-badge">🩺 TrustSkin AI · Smart Skin Screening</div>
        <h1 class="ts-title">Instant Skin Lesion Check with Built-In Safety</h1>
        <p class="ts-subtitle">
            Upload a close-up dermoscopic skin photo or pick an example below.
            TrustSkin AI gives a clear screening result — and tells you honestly when a photo is too uncertain and needs a dermatologist.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Step 1: Upload or Pick an Example Photo
# ------------------------------------------------------------------------------
examples = load_example_photos()
if "selected_example_id" not in st.session_state:
    st.session_state["selected_example_id"] = examples[0]["id"] if examples else None
if "conf_threshold" not in st.session_state:
    st.session_state["conf_threshold"] = 0.66

st.markdown('<div class="ts-step-label">Step 1</div>', unsafe_allow_html=True)
st.markdown('<div class="ts-section-heading">Choose or Upload a Skin Lesion Photo</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload a dermoscopic skin lesion photo (JPG, PNG, or TIFF)",
    type=["png", "jpg", "jpeg", "tiff"],
    help="Drag and drop a dermoscopic photo here, or click Browse files.",
)

if examples:
    st.caption("Or click any real example photo below to test TrustSkin AI instantly:")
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
            is_selected = (uploaded_file is None) and (st.session_state["selected_example_id"] == ex["id"])
            btn_label = "Selected ✓" if is_selected else "Try This"
            btn_type = "primary" if is_selected else "secondary"
            if st.button(btn_label, key=f"ex_{ex['id']}", width="stretch", type=btn_type):
                st.session_state["selected_example_id"] = ex["id"]
                st.rerun()

# Resolve active image
active_image: Image.Image | None = None
active_source_label = ""
active_ground_truth: str | None = None
active_test_index: int | None = None

if uploaded_file is not None:
    active_image = Image.open(uploaded_file).convert("RGB")
    active_source_label = f"Uploaded photo: {uploaded_file.name}"
elif examples and st.session_state["selected_example_id"]:
    chosen = next(
        (ex for ex in examples if ex["id"] == st.session_state["selected_example_id"]),
        examples[0],
    )
    active_image = Image.open(chosen["path"]).convert("RGB")
    active_source_label = f"Example photo: {chosen['friendly_title']}"
    active_ground_truth = chosen["true_name"]
    active_test_index = chosen["test_index"]

st.divider()

# ------------------------------------------------------------------------------
# Step 2: Clear, Human-Friendly Screening Result
# ------------------------------------------------------------------------------
if active_image is not None:
    st.markdown('<div class="ts-step-label">Step 2</div>', unsafe_allow_html=True)
    st.markdown('<div class="ts-section-heading">Your AI Screening Result</div>', unsafe_allow_html=True)

    conf_threshold = float(st.session_state["conf_threshold"])
    img_col, res_col = st.columns([1.0, 1.35], gap="large")

    with img_col:
        show_focus = st.toggle(
            "Show AI Focus Area",
            value=False,
            help="Overlays a heatmap showing which regions of the skin lesion most influenced the AI.",
        )

    result = run_screening(active_image, include_gradcam=show_focus)

    if not result["loaded"]:
        st.warning("Model weights could not be downloaded right now — showing preview mode.")

    with img_col:
        display_img = result["gradcam_img"] if (show_focus and result["gradcam_img"] is not None) else active_image
        st.image(display_img, width="stretch")
        if show_focus:
            st.caption("🔍 **AI Focus Map:** Brighter yellow/orange areas show where the AI looked most closely.")
        else:
            st.caption(active_source_label)

    with res_col:
        accepted = result["confidence"] >= conf_threshold
        is_malignant = result["is_malignant"]
        conf_pct = result["confidence"] * 100.0

        # 1. Color-coded Verdict Card
        if not accepted:
            verdict_cls = "ts-verdict ts-verdict-red"
            kicker = "🔴 Uncertain — Specialist Review Recommended"
            verdict_title = "Too Ambiguous for Automated Screening"
            verdict_body = (
                f"The closest visual match is <strong>{result['friendly_name']}</strong>, "
                "but this photo has overlapping features. Rather than guessing, TrustSkin AI recommends an in-person check with a dermatologist."
            )
            bar_color = "#EF4444"
            conf_label = "Low · Referred to Specialist"
        elif is_malignant:
            verdict_cls = "ts-verdict ts-verdict-amber"
            kicker = "🟡 Attention Needed — Potential Risk Detected"
            verdict_title = f"Possible {result['friendly_name']}"
            verdict_body = (
                "The AI detected visual patterns linked to a potentially serious skin condition. "
                "Please schedule an appointment with a dermatologist for a proper clinical exam."
            )
            bar_color = "#F59E0B"
            conf_label = "High · Prompt Check Advised" if conf_pct >= 80 else "Moderate · Check Advised"
        else:
            verdict_cls = "ts-verdict ts-verdict-green"
            kicker = "🟢 Confident — Likely Benign"
            verdict_title = f"Looks Like a {result['friendly_name']}"
            verdict_body = (
                "The AI is confident this matches a typically harmless skin condition. "
                "If the spot changes in size, shape, or color, always have a doctor take a look."
            )
            bar_color = "#10B981"
            conf_label = "High Confidence" if conf_pct >= 80 else "Moderate Confidence"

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

        # 2. Plain-English Confidence Meter
        st.markdown(
            f"""
            <div class="ts-card">
                <div class="ts-card-label">AI Confidence</div>
                <div class="ts-conf-row">
                    <span class="ts-conf-pct">{conf_pct:.0f}%</span>
                    <span class="ts-conf-tag">{conf_label}</span>
                </div>
                <div class="ts-bar-track">
                    <div class="ts-bar-fill" style="width: {min(100.0, max(3.0, conf_pct)):.1f}%; background: {bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3. What This Means (1-2 plain sentences)
        st.markdown(
            f"""
            <div class="ts-card">
                <div class="ts-card-label">What Does "{result['friendly_name']}" Mean?</div>
                <div style="font-size: 0.93rem; color: #334155; line-height: 1.52;">
                    {result['summary']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4. Top 3 Possibilities
        top3_html_parts = ['<div class="ts-card"><div class="ts-card-label">Top 3 Possibilities</div>']
        for item in result["ranked"][:3]:
            pct = item["prob"] * 100.0
            pill = '<span class="ts-risk-pill">Needs Check</span>' if item["is_malignant"] else ""
            fill = "#F59E0B" if item["is_malignant"] else "#0D9488"
            top3_html_parts.append(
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
        top3_html_parts.append("</div>")
        st.markdown("".join(top3_html_parts), unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # Subtle Educational Disclaimer
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="ts-disclaimer">
            <strong>Educational Prototype Only:</strong> TrustSkin AI is an academic deep-learning project
            (NUST SEECS CS320) built to demonstrate reliable uncertainty-aware skin lesion screening.
            It is <strong>not</strong> a medical device and cannot replace a qualified dermatologist.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # Collapsed-by-Default Viva / Technical Details Expander
    # --------------------------------------------------------------------------
    with st.expander("🔬 Technical & Research Details (For CS320 Viva)", expanded=False):
        st.caption(
            "Model: **3-Seed Calibrated ResNet-18 Deep Ensemble** (`R3s` square-root class weights + "
            "dermoscopy augmentation + per-member validation Temperature Scaling). "
            f"Weights hosted at `{HF_MODEL_REPO}`."
        )

        # Sensitivity selector
        preset_keys = list(SENSITIVITY_PRESETS.keys())
        current_idx = next(
            (i for i, k in enumerate(preset_keys) if abs(SENSITIVITY_PRESETS[k] - conf_threshold) < 1e-6),
            0,
        )
        chosen_preset = st.radio(
            "Referral Sensitivity Preset",
            preset_keys,
            index=current_idx,
            horizontal=True,
            help="Controls the calibrated confidence threshold below which lesions are referred to a specialist.",
        )
        if abs(SENSITIVITY_PRESETS[chosen_preset] - conf_threshold) > 1e-6:
            st.session_state["conf_threshold"] = SENSITIVITY_PRESETS[chosen_preset]
            st.rerun()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated Conf.", f"{result['confidence']:.1%}")
        m2.metric("Predictive Entropy", f"{result['entropy']:.3f} nats")
        m3.metric("Epistemic MI", f"{result['epistemic_mi']:.4f}")
        m4.metric("Inference Time", f"{result['inference_ms']:.0f} ms")

        if active_ground_truth is not None:
            match_txt = "✅ Correct" if result["clinical_name"] == active_ground_truth else "❌ Misclassified (Caught by Referral)" if not accepted else "❌ Misclassified"
            st.info(
                f"**MedIMeta Held-Out Test Sample #{active_test_index}** · "
                f"Ground Truth: **{active_ground_truth}** · Ensemble Result: **{match_txt}**"
            )

        compare_base = st.checkbox("Compare this lesion with the CS320 Scratch Baseline CNN", value=False)
        if compare_base:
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
else:
    st.info("Upload a dermoscopic skin lesion photo above to begin screening.")
