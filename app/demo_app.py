"""TrustSkin AI — Interactive Streamlit Demonstration Prototype (CS320 Fall 2026, P08).

Works both locally (with `checkpoints/`, `data/derm/`, `outputs/`) and on Streamlit Community Cloud
(auto-downloads trained weights from Hugging Face Hub `sikandar6858/trustskin-ai-weights` and uses
the bundled sample lesions & benchmark JSONs in `backend/assets/`).

Run locally with:
    python -m streamlit run app/demo_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trustskin.data import DEFAULT_CLASS_NAMES, LocalMedIMetaDataset, build_transforms
from trustskin.models import build_model
from trustskin.models.uncertainty_cnn import enable_mc_dropout
from trustskin.uncertainty import mutual_information, predictive_entropy
from trustskin.utils import get_device, load_config

HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "sikandar6858/trustskin-ai-weights")
SHORT_CODES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
MALIGNANT_INDICES = {0, 2}

MODEL_PRESETS = {
    "TrustSkin AI — 3-Seed Deep Ensemble (Best, Calibrated)": {
        "mode": "ensemble",
        "config": "configs/abl_r3s_resnet_sqrtw_aug.yaml",
        "members": [
            ("abl_r3s_resnet_sqrtw_aug_best.pt", 1.1405),
            ("r3s_seed43_best.pt", 1.2377),
            ("r3s_seed44_best.pt", 1.1245),
        ],
        "temperature": 1.0,
        "mc_default": 1,
        "supports_mc": False,
        "summary": "Acc 79.70% | Bal Acc 75.70% | Macro F1 74.58% | ECE 0.0204 | AURC 0.0573",
    },
    "TrustSkin AI — R3s ResNet18-MC (Sqrt Weights, Calibrated)": {
        "mode": "single",
        "config": "configs/abl_r3s_resnet_sqrtw_aug.yaml",
        "checkpoint": "abl_r3s_resnet_sqrtw_aug_best.pt",
        "temperature": 1.1405,
        "mc_default": 25,
        "supports_mc": True,
        "summary": "Acc 78.84% | Bal Acc 70.37% | Macro F1 70.72% | ECE 0.0486 | AURC 0.0626",
    },
    "CS320 Reference — Baseline CNN (Scratch)": {
        "mode": "single",
        "config": "configs/baseline_cnn.yaml",
        "checkpoint": "baseline_cnn_best.pt",
        "temperature": 1.0000,
        "mc_default": 1,
        "supports_mc": False,
        "summary": "Acc 66.07% | Bal Acc 30.85% | Macro F1 34.61% | ECE 0.0546 | AURC 0.1334",
    },
}

st.set_page_config(
    page_title="TrustSkin AI — Reliable Skin Lesion Classification",
    page_icon="🩺",
    layout="wide",
)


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


@st.cache_resource
def load_model_bundle(preset_name: str):
    """Load single model or 3-seed Deep Ensemble (pure-PyTorch fallback; no torchvision needed)."""
    spec = MODEL_PRESETS[preset_name]
    cfg = load_config(PROJECT_ROOT / spec["config"])
    model_cfg = dict(cfg["model"])
    if model_cfg.get("type") == "resnet18_mc":
        model_cfg["pretrained"] = False

    device = get_device("auto")

    if spec["mode"] == "ensemble":
        models_and_temps = []
        all_loaded = True
        for ckpt_name, temp in spec["members"]:
            m = build_model(model_cfg).to(device)
            ckpt_file = _resolve_checkpoint(ckpt_name)
            if ckpt_file is not None and ckpt_file.exists():
                ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
                m.load_state_dict(ckpt["model_state_dict"])
            else:
                all_loaded = False
            m.eval()
            models_and_temps.append((m, temp))
        return models_and_temps, cfg, device, all_loaded

    model = build_model(model_cfg).to(device)
    ckpt_file = _resolve_checkpoint(spec["checkpoint"])
    loaded = False
    if ckpt_file is not None and ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        loaded = True
    return model, cfg, device, loaded


@st.cache_data
def get_test_case_presets() -> dict[str, dict]:
    """Load curated held-out MedIMeta test lesions from local data/derm or bundled cloud assets."""
    # Cloud-safe bundled samples first if data/derm is absent
    bundled_dir = PROJECT_ROOT / "backend" / "assets" / "samples"
    manifest_file = bundled_dir / "manifest.json"
    derm_dir = PROJECT_ROOT / "data" / "derm"
    ens_csv = PROJECT_ROOT / "outputs" / "tables" / "deep_ensemble_test_predictions.csv"

    if (derm_dir / "info.yaml").exists() and ens_csv.exists():
        ds = LocalMedIMetaDataset(derm_dir, task_name="disease category", split="test")
        df = pd.read_csv(ens_csv)
        presets: dict[str, dict] = {}
        queries = [
            ("Clear Benign Nevus (High Confidence)", df[(df["true_label"] == 1) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False)),
            ("Malignant Melanoma (Correctly Detected)", df[(df["true_label"] == 0) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False)),
            ("Rare Dermatofibroma (Baseline Failed, Ensemble Solved)", df[(df["true_label"] == 5) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False)),
            ("Ambiguous / High-Uncertainty Lesion (Should Refer)", df.sort_values("entropy", ascending=False)),
            ("Difficult Misclassified Melanoma (Uncertain Error)", df[(df["true_label"] == 0) & (df["correct"] == 0)].sort_values("entropy", ascending=False)),
        ]
        for label, sub in queries:
            if len(sub) > 0:
                row = sub.iloc[0]
                idx = int(row["sample_idx"])
                presets[label] = {
                    "sample_idx": idx,
                    "path": str(derm_dir / ds.rel_paths[idx]),
                    "true_label": int(row["true_label"]),
                    "true_name": DEFAULT_CLASS_NAMES[int(row["true_label"])],
                }
        return presets

    if manifest_file.exists():
        with manifest_file.open("r", encoding="utf-8") as f:
            items = json.load(f)
        return {
            f"{it['title']} — {it['subtitle']}": {
                "sample_idx": it["test_index"],
                "path": str(bundled_dir / f"{it['id']}.jpg"),
                "true_label": it["true_label_idx"],
                "true_name": it["true_name"],
            }
            for it in items
            if (bundled_dir / f"{it['id']}.jpg").exists()
        }
    return {}


@st.cache_data
def load_benchmark_tables() -> dict[str, pd.DataFrame]:
    """Load benchmark tables from outputs/tables/ locally or backend/assets/benchmarks/ in cloud."""
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    bundled_json = PROJECT_ROOT / "backend" / "assets" / "benchmarks" / "benchmarks.json"

    result: dict[str, pd.DataFrame] = {}
    csv_map = {
        "ablation_ladder": "ablation_ladder.csv",
        "uncertainty_comparison": "uncertainty_method_comparison.csv",
        "mcnemar_tests": "mcnemar_tests.csv",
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


def run_inference(
    image: Image.Image,
    preset_name: str,
    mc_samples: int,
    temperature: float,
) -> dict:
    """Run deterministic, MC Dropout, or 3-Seed Deep Ensemble calibrated inference on one RGB image."""
    bundle, cfg, device, loaded = load_model_bundle(preset_name)
    spec = MODEL_PRESETS[preset_name]

    tf = build_transforms(
        image_size=cfg["dataset"]["image_size"],
        mean=cfg["dataset"]["normalize_mean"],
        std=cfg["dataset"]["normalize_std"],
        augment=False,
    )
    x = tf(image).unsqueeze(0).to(device)

    if spec["mode"] == "ensemble":
        member_probs = []
        with torch.no_grad():
            for model, member_t in bundle:
                model.eval()
                logits = model(x) / float(member_t)
                member_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
        stack = np.stack(member_probs, axis=0)
        mean_probs = np.mean(stack, axis=0)[0]
        pred_idx = int(np.argmax(mean_probs))
        return {
            "loaded": loaded,
            "mean_probs": mean_probs,
            "pred_idx": pred_idx,
            "pred_name": DEFAULT_CLASS_NAMES[pred_idx],
            "confidence": float(mean_probs[pred_idx]),
            "entropy": float(predictive_entropy(mean_probs)),
            "epistemic_mi": float(mutual_information(stack)[0]),
        }

    model = bundle
    effective_passes = mc_samples if spec["supports_mc"] else 1
    if effective_passes > 1:
        enable_mc_dropout(model)
    else:
        model.eval()

    passes = []
    with torch.no_grad():
        for _ in range(effective_passes):
            logits = model(x) / float(temperature)
            passes.append(F.softmax(logits, dim=-1).cpu().numpy())

    mc_probs = np.stack(passes, axis=0)
    mean_probs = np.mean(mc_probs, axis=0)[0]
    pred_idx = int(np.argmax(mean_probs))
    return {
        "loaded": loaded,
        "mean_probs": mean_probs,
        "pred_idx": pred_idx,
        "pred_name": DEFAULT_CLASS_NAMES[pred_idx],
        "confidence": float(mean_probs[pred_idx]),
        "entropy": float(predictive_entropy(mean_probs)),
        "epistemic_mi": float(mutual_information(mc_probs)[0]) if effective_passes > 1 else 0.0,
    }


def render_prediction_card(
    title: str,
    result: dict,
    conf_threshold: float,
    true_label_name: str | None = None,
) -> None:
    """Render triage decision, reliability metrics, and class probability breakdown."""
    st.markdown(f"### {title}")
    if not result["loaded"]:
        st.warning("One or more checkpoints could not be loaded — running in preview mode.")

    accepted = result["confidence"] >= conf_threshold
    pred_idx = result["pred_idx"]
    is_malignant = pred_idx in MALIGNANT_INDICES

    if accepted:
        if is_malignant:
            st.warning(
                f"**ACCEPT PREDICTION (Malignant Class):** `{result['pred_name']}` "
                f"(Calibrated Confidence: **{result['confidence']:.1%}** ≥ {conf_threshold:.0%})"
            )
        else:
            st.success(
                f"**ACCEPT PREDICTION:** `{result['pred_name']}` "
                f"(Calibrated Confidence: **{result['confidence']:.1%}** ≥ {conf_threshold:.0%})"
            )
    else:
        st.error(
            f"**REFER TO DERMATOLOGIST (UNCERTAIN):** Top guess is `{result['pred_name']}`, "
            f"but calibrated confidence (**{result['confidence']:.1%}**) is below threshold (**{conf_threshold:.0%}**)."
        )

    if true_label_name is not None:
        match_icon = "✅ Correct" if result["pred_name"] == true_label_name else "❌ Misclassified"
        st.caption(f"Held-out MedIMeta Ground Truth: **{true_label_name}** ({match_icon})")

    c1, c2, c3 = st.columns(3)
    c1.metric("Calibrated Confidence", f"{result['confidence']:.1%}")
    c2.metric("Predictive Entropy", f"{result['entropy']:.3f} nats")
    c3.metric("Epistemic MI (BALD)", f"{result['epistemic_mi']:.4f}")

    prob_df = pd.DataFrame(
        {
            "Lesion Class": [f"{SHORT_CODES[i]} — {DEFAULT_CLASS_NAMES[i]}" for i in range(7)],
            "Probability": result["mean_probs"],
        }
    ).sort_values("Probability", ascending=False)
    st.bar_chart(prob_df.set_index("Lesion Class"), height=230)


# --- Header ---
st.title("🩺 TrustSkin AI — Reliable Recognition of Difficult Skin Lesions")
st.caption(
    "CS320: Artificial Neural Networks & Deep Learning (BSAI-2k24, Fall 2026) — Project P08 | "
    "**Educational Research Prototype Only — Not Intended for Clinical Diagnosis or Medical Use**"
)

tab_triage, tab_dashboard, tab_about = st.tabs(
    [
        "🔬 Live Lesion Triage",
        "📊 Controlled Ablations & Statistical Evidence",
        "📘 Methodology & Team",
    ]
)

# ==============================================================================
# TAB 1: LIVE SKIN LESION TRIAGE
# ==============================================================================
with tab_triage:
    with st.sidebar:
        st.header("Triage Controls")
        selected_model = st.selectbox("Primary Model", list(MODEL_PRESETS.keys()), index=0)
        compare_baseline = st.checkbox(
            "Side-by-Side: Compare vs. Baseline CNN",
            value=True,
            disabled=(selected_model == "CS320 Reference — Baseline CNN (Scratch)"),
        )
        preset = MODEL_PRESETS[selected_model]
        st.caption(preset["summary"])

        mc_samples = st.slider(
            "MC Dropout Passes (T)",
            min_value=5,
            max_value=40,
            value=preset["mc_default"] if preset["supports_mc"] else 25,
            step=5,
            disabled=not preset["supports_mc"],
        )
        temperature = st.number_input(
            "Calibrated Temperature (T)",
            min_value=0.1,
            max_value=5.0,
            value=float(preset["temperature"]),
            step=0.05,
            disabled=(preset["mode"] == "ensemble"),
            help="Deep Ensemble uses each member's own validation-fit temperature (1.14, 1.24, 1.12).",
        )
        conf_threshold = st.slider(
            "Selective Confidence Threshold",
            min_value=0.25,
            max_value=0.98,
            value=0.66,
            step=0.01,
            help="Predictions below this calibrated confidence are referred to human review. "
            "On Deep Ensemble test set: 0.66 ≈ 70% coverage (catches 66% of remaining malignant errors).",
        )

    test_presets = get_test_case_presets()
    input_mode = st.radio(
        "Image Source",
        ["Pick a Held-Out MedIMeta Test Lesion", "Upload Custom Dermoscopic Image"],
        horizontal=True,
    )

    image: Image.Image | None = None
    true_label_name: str | None = None
    image_caption = ""

    if input_mode == "Pick a Held-Out MedIMeta Test Lesion":
        if test_presets:
            choice = st.selectbox("Select Real Test Case", list(test_presets.keys()))
            meta = test_presets[choice]
            image = Image.open(meta["path"]).convert("RGB")
            true_label_name = meta["true_name"]
            image_caption = f"MedIMeta Test Sample #{meta['sample_idx']}"
        else:
            st.info("No bundled test samples found. Switch to Upload mode.")
    else:
        uploaded = st.file_uploader("Upload a dermoscopic skin lesion image", type=["png", "jpg", "jpeg", "tiff"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            image_caption = f"Uploaded: {uploaded.name}"

    if image is not None:
        img_col, res_col = st.columns([0.9, 2.1])
        with img_col:
            st.image(image, caption=image_caption, width="stretch")
            st.info(
                "**Deep Ensemble Triage Guide (Test Set, ECE = 0.0204):**\n"
                "- Threshold `0.49` → ~90% coverage, catches **34%** of malignant errors\n"
                "- Threshold `0.58` → ~80% coverage, catches **56%** of malignant errors\n"
                "- Threshold `0.66` → ~70% coverage, catches **66%** of malignant errors (**93.6%** malignant safety!)"
            )

        with res_col:
            primary_res = run_inference(image, selected_model, mc_samples, temperature)
            if compare_baseline and selected_model != "CS320 Reference — Baseline CNN (Scratch)":
                baseline_res = run_inference(
                    image,
                    "CS320 Reference — Baseline CNN (Scratch)",
                    mc_samples=1,
                    temperature=1.0,
                )
                left, right = st.columns(2)
                with left:
                    render_prediction_card("TrustSkin AI (Selected)", primary_res, conf_threshold, true_label_name)
                with right:
                    render_prediction_card("CS320 Baseline CNN", baseline_res, conf_threshold, true_label_name)
            else:
                render_prediction_card(selected_model, primary_res, conf_threshold, true_label_name)
    else:
        st.info("Select a held-out test lesion or upload an image above to run TrustSkin AI inference.")

# ==============================================================================
# TAB 2: CONTROLLED ABLATIONS & STATISTICAL EVIDENCE DASHBOARD
# ==============================================================================
with tab_dashboard:
    bench_tables = load_benchmark_tables()
    fig_dir = PROJECT_ROOT / "outputs" / "figures"

    st.subheader("1. Single-Factor Ablation Ladder (B0 → R1 → R2 → R3/R3s)")
    if "ablation_ladder" in bench_tables:
        st.dataframe(bench_tables["ablation_ladder"], width="stretch", hide_index=True)

    st.subheader("2. Uncertainty Method Comparison (Deterministic vs. MC Dropout vs. Deep Ensemble)")
    if "uncertainty_comparison" in bench_tables:
        st.dataframe(bench_tables["uncertainty_comparison"], width="stretch", hide_index=True)

    st.subheader("3. Paired McNemar Significance Tests vs. CS320 Baseline CNN")
    if "mcnemar_tests" in bench_tables:
        mc_df = bench_tables["mcnemar_tests"]
        st.dataframe(
            mc_df[mc_df["comparison"].str.contains("deep_ensemble|abl_r3s|resnet18_mc|improved_mc_cnn")],
            width="stretch",
            hide_index=True,
        )

    available_figures = {
        "Difficult-Case Subset Comparison Across All Models": [fig_dir / "difficult_case_comparison.png"],
        "Risk–Coverage Comparison Across All Models": [fig_dir / "all_models_risk_coverage.png"],
        "Training & Validation Curves": [fig_dir / "training_curves.png"],
        "R3s Reliability: Before vs. After Temperature Scaling + MC25": [
            fig_dir / "abl_r3s_resnet_sqrtw_aug_reliability_before.png",
            fig_dir / "abl_r3s_resnet_sqrtw_aug_reliability_after.png",
        ],
        "Confusion Matrices: Baseline CNN vs. R3s ResNet18-MC": [
            fig_dir / "baseline_cnn_confusion_matrix.png",
            fig_dir / "abl_r3s_resnet_sqrtw_aug_confusion_matrix.png",
        ],
        "Deep Ensemble: Highest-Uncertainty Test Lesions": [fig_dir / "deep_ensemble_highest_uncertainty_grid.png"],
        "Deep Ensemble: Most Confident Errors (Failure Modes)": [fig_dir / "deep_ensemble_confident_errors_grid.png"],
    }
    present_gallery = {k: v for k, v in available_figures.items() if all(p.exists() for p in v)}
    if present_gallery:
        st.subheader("4. Visual Evidence Gallery")
        gallery_choice = st.selectbox("Inspect Report Figure", list(present_gallery.keys()))
        imgs = present_gallery[gallery_choice]
        if len(imgs) == 2:
            c1, c2 = st.columns(2)
            c1.image(str(imgs[0]), width="stretch")
            c2.image(str(imgs[1]), width="stretch")
        else:
            st.image(str(imgs[0]), width="stretch")

# ==============================================================================
# TAB 3: METHODOLOGY, TEAM & DISCLAIMER
# ==============================================================================
with tab_about:
    st.subheader("System Pipeline & Reliability Criteria")
    st.markdown(
        f"""
        **TrustSkin AI** addresses CS320 Project **P08 (Reliable Recognition of Difficult Skin Lesions)** on the
        standardized **MedIMeta Dermatoscopy** dataset (`11,720` images across 7 diagnostic classes, `58.3 : 1` class imbalance):

        1. **Strict Split Governance:** Trained strictly on `train` (`10,015`), model-selected and calibrated strictly on `val` (`193`), and evaluated once on `test` (`1,512`).
        2. **CS320 Reference Baseline:** 3-block scratch CNN (`32 → 64 → 128 → GAP → Linear(7)`), Cross-Entropy, Adam `1e-3`, 20 epochs.
        3. **Controlled Ablation Ladder:** Isolated transfer learning (`R1`), dermoscopy augmentation (`R2`), linear vs. square-root class weights (`R3` vs. `R3s`), and uncertainty estimation methods (`Deterministic` vs. `MC Dropout` vs. `3-Seed Deep Ensemble`).
        4. **Calibration & Selective Triage:** Post-hoc Temperature Scaling + 3-Seed Deep Ensemble achieves **`ECE = 0.0204`**, **`Balanced Acc = 75.70%`**, **`Macro F1 = 74.58%`**, **`AURC = 0.0573`** (-57% selective risk), and **`93.6%` malignant-case safety** at 70% coverage (McNemar $p = 7.4 \\times 10^{{-71}}$ on `hard_6_non_nv`).
        5. **Hosted Model Weights:** Publicly archived on Hugging Face Hub (`{HF_MODEL_REPO}`).

        ### Group Members (NUST SEECS — BSAI-2k24)
        - **Alap Gohar (502082):** Dataset Preparation, EDA & Baseline CNN Development
        - **Muhammad Sikandar Hussain (502808):** Uncertainty Estimation (MC Dropout & Deep Ensemble) & Model Improvement
        - **Shaheer Muzaffar Khan (509535):** Confidence Calibration (Temperature Scaling) & Selective Classification

        > **Educational Disclaimer:** This system is an academic machine-learning prototype for CS320 and is **not** validated or intended for clinical diagnosis or patient care.
        """
    )
