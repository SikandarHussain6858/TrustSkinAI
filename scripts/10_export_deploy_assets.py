"""Step 10: Export lightweight deployment assets (5 sample lesions + benchmark JSONs) into backend/assets/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trustskin.data import DEFAULT_CLASS_NAMES, LocalMedIMetaDataset

SHORT_CODES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


def export_samples() -> list[dict]:
    derm_dir = PROJECT_ROOT / "data" / "derm"
    pred_csv = PROJECT_ROOT / "outputs" / "tables" / "deep_ensemble_test_predictions.csv"
    samples_dir = PROJECT_ROOT / "backend" / "assets" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    ds = LocalMedIMetaDataset(derm_dir, task_name="disease category", split="test")
    df = pd.read_csv(pred_csv)

    queries = [
        (
            "clear_nevus",
            "Clear Benign Nevus",
            "High-confidence benign case (Ensemble & Baseline agree)",
            df[(df["true_label"] == 1) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False),
        ),
        (
            "malignant_melanoma",
            "Malignant Melanoma",
            "High-risk malignant lesion detected by TrustSkin AI",
            df[(df["true_label"] == 0) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False),
        ),
        (
            "rare_dermatofibroma",
            "Rare Dermatofibroma",
            "1.15% minority class — Baseline failed (0% recall), Ensemble solved",
            df[(df["true_label"] == 5) & (df["correct"] == 1)].sort_values("conf_cal", ascending=False),
        ),
        (
            "ambiguous_uncertain",
            "Ambiguous High-Uncertainty Lesion",
            "Visually overlapping lesion — should be referred to dermatologist",
            df.sort_values("entropy", ascending=False),
        ),
        (
            "difficult_melanoma_error",
            "Difficult Misclassified Melanoma",
            "High-entropy malignant error caught by selective referral at 70% coverage",
            df[(df["true_label"] == 0) & (df["correct"] == 0)].sort_values("entropy", ascending=False),
        ),
    ]

    manifest = []
    for sample_id, title, subtitle, sub in queries:
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        idx = int(row["sample_idx"])
        true_idx = int(row["true_label"])
        src_img = derm_dir / ds.rel_paths[idx]
        dst_img = samples_dir / f"{sample_id}.jpg"
        with Image.open(src_img) as im:
            im.convert("RGB").resize((224, 224), Image.LANCZOS).save(dst_img, format="JPEG", quality=92)

        manifest.append(
            {
                "id": sample_id,
                "title": title,
                "subtitle": subtitle,
                "test_index": idx,
                "true_label_idx": true_idx,
                "true_code": SHORT_CODES[true_idx],
                "true_name": DEFAULT_CLASS_NAMES[true_idx],
                "image_url": f"/static/samples/{sample_id}.jpg",
            }
        )

    with (samples_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def export_benchmarks() -> dict:
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    bench_dir = PROJECT_ROOT / "backend" / "assets" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    payload: dict = {}
    csv_map = {
        "ablation_ladder": "ablation_ladder.csv",
        "uncertainty_comparison": "uncertainty_method_comparison.csv",
        "difficult_case_metrics": "difficult_case_metrics.csv",
        "mcnemar_tests": "mcnemar_tests.csv",
        "bootstrap_ci": "bootstrap_ci.csv",
    }
    for key, filename in csv_map.items():
        path = tables_dir / filename
        if path.exists():
            df = pd.read_csv(path)
            payload[key] = json.loads(df.to_json(orient="records"))
        else:
            payload[key] = []

    with (bench_dir / "benchmarks.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    samples = export_samples()
    bench = export_benchmarks()
    print(f"Exported {len(samples)} sample lesions to backend/assets/samples/")
    print("Exported benchmark tables:", {k: len(v) for k, v in bench.items()})
