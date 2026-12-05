"""Step 9: Generate publication-ready Week 15 Technical Report PDF & Week 17 16:9 Slide Deck PDF."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#0D7377")
LIGHT_BG = colors.HexColor("#F2F5F9")
BORDER = colors.HexColor("#CBD5E1")
MUTED = colors.HexColor("#475569")
DARK_TEXT = colors.HexColor("#1E293B")


def scaled_image(path: Path, max_w: float, max_h: float, max_px: int = 1400) -> Image | None:
    """Return a ReportLab Image scaled proportionally within (max_w, max_h) with crisp JPEG compression."""
    if not path.exists():
        return None
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_px:
            scale = max_px / float(max(w, h))
            rgb = rgb.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        buf.seek(0)
    ratio = min(max_w / float(w), max_h / float(h))
    return Image(buf, width=w * ratio, height=h * ratio)


def styled_table(data: list[list[str]], col_widths: list[float] | None = None, font_size: float = 8.0) -> Table:
    """Create a clean academic table with navy header and alternating zebra rows."""
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 1), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), LIGHT_BG))
    # Highlight final ensemble row if present
    if len(data) > 2 and ("Deep Ensemble" in data[-1][0] or "deep_ensemble" in data[-1][0] or "Ens" in data[-1][0]):
        style.append(("FONTNAME", (0, len(data) - 1), (-1, len(data) - 1), "Helvetica-Bold"))
        style.append(("BACKGROUND", (0, len(data) - 1), (-1, len(data) - 1), colors.HexColor("#E6F4F1")))
    t.setStyle(TableStyle(style))
    return t


def _add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(1.8 * cm, 1.1 * cm, "CS320 Fall 2026 | Project P08: TrustSkin AI (Educational Prototype Only)")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_technical_report_pdf() -> Path:
    """Build report/TrustSkinAI_Technical_Report.pdf with all 10 CS320 sections and embedded figures."""
    out_pdf = REPORT_DIR / "TrustSkinAI_Technical_Report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="TrustSkin AI — CS320 Technical Report",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("TitleS", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, textColor=NAVY, spaceAfter=4)
    sub_s = ParagraphStyle("SubS", parent=styles["Normal"], fontName="Helvetica", fontSize=10, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10)
    h1_s = ParagraphStyle("H1S", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    h2_s = ParagraphStyle("H2S", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=TEAL, spaceBefore=8, spaceAfter=4)
    body_s = ParagraphStyle("BodyS", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13.2, textColor=DARK_TEXT, alignment=TA_JUSTIFY, spaceAfter=6)
    bullet_s = ParagraphStyle("BulletS", parent=body_s, leftIndent=14, bulletIndent=6, spaceAfter=3)
    cap_s = ParagraphStyle("CapS", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.2, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8)
    box_s = ParagraphStyle("BoxS", parent=body_s, backColor=LIGHT_BG, borderColor=NAVY, borderWidth=0.6, borderPadding=6, fontSize=8.8)

    content_w = A4[0] - 3.6 * cm
    story = []

    # Title Banner
    story.append(Paragraph("National University of Sciences &amp; Technology (NUST) — SEECS", sub_s))
    story.append(Paragraph("TrustSkin AI: Reliable Recognition of Difficult Skin Lesions", title_s))
    story.append(Paragraph("CS320: Artificial Neural Networks &amp; Deep Learning (BSAI-2k24, Fall 2026) — Project P08 Technical Report", sub_s))
    story.append(Paragraph("<b>Group Members:</b> Alap Gohar (502082) &nbsp;|&nbsp; Muhammad Sikandar Hussain (502808) &nbsp;|&nbsp; Shaheer Muzaffar Khan (509535)", sub_s))
    story.append(Paragraph("<b>Educational Use Only:</b> This project is an academic machine-learning research prototype developed for CS320 and is not intended for clinical diagnosis, treatment, or medical deployment.", box_s))
    story.append(Spacer(1, 6))

    # Section 1
    story.append(Paragraph("1. Problem and Motivation", h1_s))
    story.append(Paragraph(
        "Automated dermoscopic skin lesion classification is challenging because visually distinct pathologies (such as early Melanoma vs. Benign Keratosis or atypical Melanocytic Nevi) share overlapping pigment and border cues, while real-world benchmarks exhibit severe class imbalance. In safety-sensitive screening, raw accuracy is an inadequate reliability measure: a classifier can achieve deceptively high accuracy by predicting the majority benign class while failing on rare or malignant lesions—and neural networks are frequently overconfident when wrong.",
        body_s,
    ))
    story.append(Paragraph(
        "<b>TrustSkin AI</b> addresses CS320 Project P08 by defining reliability across three measurable criteria: (1) <b>balanced difficult-case competence</b> (Balanced Accuracy, Macro F1, per-class recall, and paired McNemar significance tests), (2) <b>uncertainty &amp; confidence calibration</b> (ECE, Brier Score, Error-Detection AUROC), and (3) <b>selective classification</b> (abstaining and referring uncertain lesions to a dermatologist, evaluated via Coverage–Risk curves, AURC, and malignant error capture rate).",
        body_s,
    ))

    # Section 2
    story.append(Paragraph("2. Dataset and Selected Task", h1_s))
    story.append(Paragraph(
        "We use the standardized <b>MedIMeta Dermatoscopy (derm)</b> dataset (Woerner et al., 2025; HAM10000 / ISIC 2018), consisting of 11,720 RGB images (224x224, uint8) across 7 mutually exclusive diagnostic classes (task: <i>disease category</i>). Local EDA verified 0 missing values, 11,720 unique source images, and 0 cross-split overlap across the official predefined splits (train: 10,015; val: 193; test: 1,512), with training RGB statistics mean=[0.7607, 0.5412, 0.5641] and std=[0.1376, 0.1596, 0.1785].",
        body_s,
    ))
    ds_table = [
        ["ID", "Code", "Lesion Category", "Train", "Train %", "Val", "Test"],
        ["0", "MEL", "Melanoma (malignant)", "1,113", "11.11%", "21", "171"],
        ["1", "NV", "Melanocytic nevus", "6,705", "66.95%", "123", "909"],
        ["2", "BCC", "Basal cell carcinoma (malignant)", "514", "5.13%", "15", "93"],
        ["3", "AKIEC", "Actinic keratosis / Bowen's disease", "327", "3.27%", "8", "43"],
        ["4", "BKL", "Benign keratosis", "1,099", "10.97%", "22", "217"],
        ["5", "DF", "Dermatofibroma (rarest)", "115", "1.15%", "1", "44"],
        ["6", "VASC", "Vascular lesion", "142", "1.42%", "3", "35"],
        ["—", "Total", "All 7 Classes (58.3:1 Imbalance)", "10,015", "100%", "193", "1,512"],
    ]
    story.append(styled_table(ds_table, col_widths=[1.0*cm, 1.5*cm, 6.2*cm, 2.0*cm, 2.0*cm, 1.8*cm, 2.0*cm], font_size=8.0))
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "<b>Key Dataset Insights:</b> (a) Extreme 58.3:1 class imbalance means a majority-class NV predictor attains 60.1% test accuracy with only 14.3% balanced accuracy. (b) The official validation split has only 193 samples (1 DF, 3 VASC), causing val_macro_f1 to jump ±14 points from a single DF image. We therefore use continuous <b>val_loss</b> for checkpoint selection and single-parameter <b>Temperature Scaling</b> for low-variance calibration.",
        body_s,
    ))
    eda_img = scaled_image(FIG_DIR / "eda_class_distribution.png", content_w, 6.2 * cm)
    if eda_img:
        story.append(KeepTogether([eda_img, Paragraph("Figure 1: MedIMeta Dermatoscopy class distribution (linear &amp; log scale) showing 58.3:1 imbalance and small official validation split.", cap_s)]))

    # Section 3
    story.append(Paragraph("3. Reference Baseline", h1_s))
    story.append(Paragraph(
        "Strictly following the CS320 common suggested baseline (configs/baseline_cnn.yaml), we implemented a 3-block scratch CNN (Conv 3x3: 32 -> 64 -> 128 filters with padding 1, ReLU, 2x2 MaxPool, Global Average Pooling, Linear(128, 7)) trained from random initialization with Adam (lr=1e-3), standard Cross-Entropy Loss, batch size 64, 20 epochs, and no augmentation or pretrained weights (best val_loss at epoch 18).",
        body_s,
    ))

    # Section 4
    story.append(Paragraph("4. Proposed Approach and Technical Justification", h1_s))
    for item in [
        "<b>Single-Factor Ablation Ladder:</b> Starting from BaselineCNN (B0), we add one change at a time: R1 (pretrained ResNet-18 + Dropout(0.3) head, plain CE, no aug), R2 (+ dermoscopy-valid flips/rotations/color jitter), R3 vs. R3s (+ linear power=1.0 vs. square-root power=0.5 train-only class weights, mean-normalized to 1.0). We also evaluate a scratch 4-block UncertaintyCNN (improved_mc_cnn) to document linear-weight trade-offs.",
        "<b>Uncertainty Estimation Comparison:</b> Compares calibrated Deterministic Softmax, Monte Carlo Dropout (T=25 stochastic passes with BatchNorm frozen via enable_mc_dropout()), and a 3-Seed Deep Ensemble (independent seeds 42, 43, 44 of R3s), computing Predictive Entropy H(p) and Mutual Information (BALD).",
        "<b>Post-Hoc Temperature Scaling:</b> Single positive scalar T > 0 fit strictly on val NLL via L-BFGS to soften overconfident logits without changing top-1 predictions.",
        "<b>Selective Classification &amp; Formal Difficult-Case Criteria:</b> Thresholds are selected on matched validation scores. Three difficult subsets were defined prior to Phase 5: hard_6_non_nv (n=603), confusable_triad_mel_nv_bkl (n=1,297), and baseline_failures (n=513, analysis only).",
    ]:
        story.append(Paragraph(f"• {item}", bullet_s))

    # Section 5
    story.append(Paragraph("5. Experimental Setup and Reproducibility", h1_s))
    story.append(Paragraph(
        "The test split (n=1,512) was never used for training, early stopping, model choice (R3s achieved highest val_macro_f1=0.7564 vs. 0.7433 for R3 and 0.6776 for R2), temperature fitting, or threshold selection. All runs used deterministic seeds (42, 43, 44), version-controlled YAML configs, Google Colab Tesla T4 GPU (PyTorch 2.14.1+cu130), 17/17 passing pytest tests, 1,000-resample bootstrap 95% CIs, and exact paired McNemar tests.",
        body_s,
    ))

    # Section 6
    story.append(Paragraph("6. Results and Controlled Comparisons", h1_s))
    story.append(Paragraph("6.1 Single-Factor Ablation Ladder (Test Split, n = 1,512, with 95% Bootstrap CIs)", h2_s))
    ablation_tbl = [
        ["Step / Model", "Acc [95% CI]", "Bal Acc [95% CI]", "Macro F1 [95% CI]", "ECE (After)", "Brier", "AURC", "Err-AUROC"],
        ["B0: baseline_cnn", "66.1% [63.7,68.4]", "30.9% [27.7,34.2]", "34.6% [30.5,38.6]", "0.0546", "0.4462", "0.1334", "0.8110"],
        ["B0-Cal: +Temp Scaling", "66.1% [63.7,68.4]", "30.9% [27.7,34.2]", "34.6% [30.5,38.6]", "0.0666", "0.4485", "0.1335", "0.8123"],
        ["S1: improved_mc_cnn", "49.9% [47.6,52.4]", "44.2% [40.6,47.7]", "34.3% [31.5,36.8]", "0.0770", "0.5724", "0.2511", "0.7875"],
        ["R1: ResNet18 CE no-aug", "76.4% [74.3,78.6]", "53.8% [49.6,57.9]", "58.0% [53.4,62.0]", "0.0779", "0.3418", "0.0747", "0.8359"],
        ["R2: + Augmentation", "79.8% [77.8,81.8]", "67.3% [63.4,71.4]", "67.9% [64.0,71.4]", "0.0726", "0.2955", "0.0578", "0.8389"],
        ["R3: + Linear Weights", "77.3% [75.1,79.3]", "74.0% [70.0,77.7]", "70.1% [66.4,73.4]", "0.0587", "0.3218", "0.0754", "0.8275"],
        ["R3s: + Sqrt Weights", "78.8% [76.7,80.9]", "70.4% [66.2,74.4]", "70.7% [66.6,74.0]", "0.0486", "0.2971", "0.0626", "0.8407"],
        ["Ens: Deep Ensemble (3x)", "79.7% [77.8,81.8]", "75.7% [71.7,79.6]", "74.6% [71.0,77.6]", "0.0204", "0.2815", "0.0573", "0.8450"],
    ]
    story.append(styled_table(ablation_tbl, col_widths=[3.6*cm, 2.5*cm, 2.5*cm, 2.5*cm, 1.5*cm, 1.3*cm, 1.3*cm, 1.5*cm], font_size=7.3))
    story.append(Spacer(1, 6))

    story.append(Paragraph("6.2 Uncertainty Method Comparison (Identical R3s Architecture + Temp Scaling)", h2_s))
    unc_tbl = [
        ["Uncertainty Method", "Accuracy", "Bal Acc", "Macro F1", "ECE ↓", "Brier ↓", "AURC ↓", "Err-AUROC (Conf/Ent/MI)"],
        ["Deterministic Softmax (1 model, TS)", "78.84%", "70.46%", "70.58%", "0.0505", "0.2980", "0.0629", "0.8388 / 0.8393 / 0.5000"],
        ["MC Dropout (1 model, T=25, TS)", "79.17%", "70.98%", "71.04%", "0.0450", "0.2970", "0.0620", "0.8342 / 0.8369 / 0.8043"],
        ["Deep Ensemble (3 seeds, TS)", "79.70%", "75.70%", "74.58%", "0.0204", "0.2815", "0.0573", "0.8450 / 0.8441 / 0.7484"],
    ]
    story.append(styled_table(unc_tbl, col_widths=[4.6*cm, 1.4*cm, 1.4*cm, 1.5*cm, 1.3*cm, 1.3*cm, 1.3*cm, 3.9*cm], font_size=7.5))
    story.append(Spacer(1, 6))

    story.append(Paragraph("6.3 Formal Difficult-Case Subsets &amp; Paired McNemar Significance vs. Baseline CNN", h2_s))
    diff_tbl = [
        ["Model", "Hard-6 Acc / AURC", "Triad Bal Acc", "Base Errors Fixed", "McNemar (Hard-6)", "McNemar (All)"],
        ["baseline_cnn", "23.88% / 0.7718", "49.45%", "0 / 513 (0.0%)", "—", "—"],
        ["abl_r1_resnet_ce_noaug", "49.59% / 0.4278", "65.51%", "232 / 513 (45.2%)", "+155 (p=1.1e-26)", "+156 (p=1.6e-19)"],
        ["abl_r2_resnet_ce_aug", "59.04% / 0.2560", "66.93%", "281 / 513 (54.8%)", "+212 (p=2.3e-42)", "+208 (p=6.6e-30)"],
        ["abl_r3s_resnet_sqrtw_aug", "66.67% / 0.1621", "71.91%", "321 / 513 (62.6%)", "+258 (p=4.5e-54)", "+193 (p=3.3e-20)"],
        ["deep_ensemble (3x R3s)", "73.30% / 0.1068", "75.02%", "341 / 513 (66.5%)", "+298 (p=7.4e-71)", "+206 (p=1.3e-21)"],
    ]
    story.append(styled_table(diff_tbl, col_widths=[3.7*cm, 3.0*cm, 2.2*cm, 2.8*cm, 2.7*cm, 2.6*cm], font_size=7.4))

    rc_img = scaled_image(FIG_DIR / "all_models_risk_coverage.png", content_w * 0.49, 6.2 * cm)
    dc_img = scaled_image(FIG_DIR / "difficult_case_comparison.png", content_w * 0.49, 6.2 * cm)
    if rc_img and dc_img:
        pair = Table([[rc_img, dc_img]], colWidths=[content_w * 0.5, content_w * 0.5])
        pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(Spacer(1, 6))
        story.append(KeepTogether([pair, Paragraph("Figure 2: (Left) Controlled Risk–Coverage comparison across all models. (Right) Accuracy across formal difficult-case subsets.", cap_s)]))

    rel_b = scaled_image(FIG_DIR / "abl_r3s_resnet_sqrtw_aug_reliability_before.png", content_w * 0.48, 5.8 * cm)
    rel_a = scaled_image(FIG_DIR / "abl_r3s_resnet_sqrtw_aug_reliability_after.png", content_w * 0.48, 5.8 * cm)
    if rel_b and rel_a:
        pair2 = Table([[rel_b, rel_a]], colWidths=[content_w * 0.5, content_w * 0.5])
        pair2.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(KeepTogether([pair2, Paragraph("Figure 3: Reliability diagrams for R3s before (ECE=0.0693) and after Temperature Scaling + MC25 (ECE=0.0486); 3-seed ensembling reduces ECE further to 0.0204.", cap_s)]))

    # Section 7
    story.append(Paragraph("7. Error Analysis and Discussion", h1_s))
    story.append(Paragraph(
        "<b>Baseline Majority-Class Collapse:</b> BaselineCNN achieved 66.07% accuracy solely by over-predicting NV (94.1% recall), failing completely on DF (0% recall) and missing 200/264 malignant lesions (MEL+BCC). Post-hoc Temperature Scaling alone (B0-Cal) could not fix an under-powered feature extractor (ECE 0.0546 -> 0.0666).",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Controlled Negative Finding (Scratch improved_mc_cnn):</b> Applying harsh 58x linear inverse-frequency weights to a small scratch CNN lifted hard_6_non_nv accuracy (23.9% -> 43.8%, p=8.4e-17) but induced 244 NV -> MEL false alarms, regressing overall accuracy to 49.93% (McNemar -244, p=1.5e-24). Softening to square-root weights (R3s) on ResNet-18 resolved this trade-off, jumping MEL recall from 40.4% (R2) to 70.8% (R3s) while improving ECE to 0.0486.",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Deep Ensemble Difficult-Case &amp; Malignant Safety Gains:</b> Ensembling 3 independent R3s seeds cut total errors from 513 -> 307 and cut malignant errors by <b>75%</b> (200 -> 50: 89.2% BCC recall, 76.6% MEL recall, 77.3% DF recall). At 70% selective coverage (threshold 0.6605), the ensemble refers <b>66.0% (33/50)</b> of remaining malignant errors, leaving only 17 unreferred malignant errors out of 264 (<b>93.6% safe handling</b>).",
        body_s,
    ))

    hu_img = scaled_image(FIG_DIR / "deep_ensemble_highest_uncertainty_grid.png", content_w * 0.49, 7.0 * cm)
    ce_img = scaled_image(FIG_DIR / "deep_ensemble_confident_errors_grid.png", content_w * 0.49, 7.0 * cm)
    if hu_img and ce_img:
        pair3 = Table([[hu_img, ce_img]], colWidths=[content_w * 0.5, content_w * 0.5])
        pair3.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(KeepTogether([pair3, Paragraph("Figure 4: (Left) Top 12 highest-uncertainty test lesions correctly flagged for referral. (Right) Top 12 confident misclassifications (residual failure modes).", cap_s)]))

    # Section 8
    story.append(Paragraph("8. Limitations", h1_s))
    for lim in [
        "<b>Validation/Test Score Matching &amp; Small Val Split:</b> We identified and fixed a methodological bug where deterministic validation thresholds were applied to MC-averaged test confidences. Even after matching score types, the small official validation split (n=193, 1 DF, 3 VASC) has higher mean accuracy (~85%) than test (~79%), causing modest coverage shift on quantile thresholds.",
        "<b>Single-Seed Variance:</b> Across R3s seeds (42: 78.8%, 43: 77.6%, 44: 71.5%), single-run variance was ±3.9% accuracy—highlighting why multi-seed reporting and ensembling are essential.",
        "<b>Residual Confident Errors &amp; Compute Cost:</b> 17 malignant errors remained unreferred at 70% coverage, proving ML uncertainty reduces but never eliminates silent errors. Ensembling also triples training/inference compute relative to a single model.",
    ]:
        story.append(Paragraph(f"• {lim}", bullet_s))

    # Section 9
    story.append(Paragraph("9. Conclusion", h1_s))
    story.append(Paragraph(
        "TrustSkin AI shows through a controlled single-factor ablation ladder and paired statistical testing that reliable dermoscopic recognition requires combining pretrained representations (R1), domain-valid augmentation (R2), dampened imbalance weighting (R3s), post-hoc Temperature Scaling, and ensemble uncertainty estimation. Relative to the CS320 baseline, our 3-seed Deep Ensemble improves Balanced Accuracy by +44.9 pts (75.70%), Macro F1 by +40.0 pts (74.58%), hard-class accuracy by +49.4 pts (73.30%, McNemar p=7.4e-71), lowers ECE to 0.0204, cuts AURC by 57% (0.0573), and reaches 93.6% malignant-case safety at 70% coverage—delivered with an interactive 3-tab Streamlit prototype (app/demo_app.py).",
        body_s,
    ))

    # Section 10
    story.append(Paragraph("10. References, Contributions &amp; AI Disclosure", h1_s))
    for ref in [
        "1. Woerner, S., Jaques, A., &amp; Baumgartner, C. F. (2025). A comprehensive and easy-to-use multi-domain multi-task medical imaging meta-dataset. Scientific Data, 12, 666.",
        "2. Tschandl, P., Rosendahl, C., &amp; Kittler, H. (2018). The HAM10000 dataset. Scientific Data, 5, 180161.",
        "3. Gal, Y., &amp; Ghahramani, Z. (2016). Dropout as a Bayesian approximation. ICML.",
        "4. Lakshminarayanan, B., Pritzel, A., &amp; Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS.",
        "5. Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.",
        "6. Geifman, Y., &amp; El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.",
    ]:
        story.append(Paragraph(ref, ParagraphStyle("RefS", parent=body_s, fontSize=8.3, leading=11, spaceAfter=2)))

    story.append(Paragraph("<b>Group Contribution Statement:</b> <b>Alap Gohar (502082):</b> MedIMeta EDA, data/class-weight pipeline, CS320 Baseline CNN. <b>Muhammad Sikandar Hussain (502808):</b> MC Dropout &amp; ResNet-18 models, single-factor ablations, Deep Ensemble comparison, Colab GPU execution. <b>Shaheer Muzaffar Khan (509535):</b> Temperature Scaling, calibration metrics, selective classification, formal difficult-case statistical evaluation. All members contributed to error analysis, Streamlit UI, technical report, and viva preparation.", body_s))
    story.append(Paragraph("<b>Acknowledgement of External Code &amp; AI Tools:</b> Open-source libraries used: PyTorch, Torchvision (ImageNet ResNet-18 weights), NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, Seaborn, ReportLab, and Streamlit. An AI coding assistant (Antigravity) assisted with repository scaffolding, modular structuring, debugging Colab staging and the selective-threshold bug, unit tests, and drafting documentation. All experimental design decisions, GPU training runs, result interpretation, and final verification were performed and reviewed by the group.", body_s))

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return out_pdf


def build_presentation_slides_pdf() -> Path:
    """Build a crisp 10-slide 16:9 widescreen PDF presentation deck for Week 17 Viva."""
    out_pdf = REPORT_DIR / "TrustSkinAI_Presentation_Slides.pdf"
    page_size = (13.333 * inch, 7.5 * inch)  # 16:9 widescreen
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=page_size,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.55 * inch,
        title="TrustSkin AI — CS320 Presentation",
    )

    styles = getSampleStyleSheet()
    cover_t = ParagraphStyle("CoverT", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=30, leading=36, textColor=NAVY, alignment=TA_LEFT, spaceAfter=12)
    cover_s = ParagraphStyle("CoverS", parent=styles["Normal"], fontName="Helvetica", fontSize=15, leading=21, textColor=TEAL, spaceAfter=10)
    slide_h = ParagraphStyle("SlideH", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=22, textColor=NAVY, spaceAfter=10)
    slide_b = ParagraphStyle("SlideB", parent=styles["Normal"], fontName="Helvetica", fontSize=13, leading=19, textColor=DARK_TEXT, leftIndent=14, spaceAfter=7)
    small_b = ParagraphStyle("SmallB", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15.5, textColor=DARK_TEXT, spaceAfter=5)

    w_avail = page_size[0] - 1.4 * inch
    story = []

    def _slide_footer(canvas, d) -> None:
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, page_size[1] - 0.14 * inch, page_size[0], 0.14 * inch, stroke=0, fill=1)
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.7 * inch, 0.25 * inch, "TrustSkin AI | CS320 Fall 2026 — Project P08 (NUST SEECS)")
        canvas.drawRightString(page_size[0] - 0.7 * inch, 0.25 * inch, f"Slide {d.page} / 10")
        canvas.restoreState()

    # Slide 1: Cover
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("CS320: Artificial Neural Networks &amp; Deep Learning — Project P08", cover_s))
    story.append(Paragraph("TrustSkin AI:<br/>Reliable Recognition of Difficult Skin Lesions", cover_t))
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("<b>Alap Gohar (502082)</b> — Dataset, EDA &amp; Baseline CNN", slide_b))
    story.append(Paragraph("<b>Muhammad Sikandar Hussain (502808)</b> — Uncertainty, Ablations &amp; Deep Ensemble", slide_b))
    story.append(Paragraph("<b>Shaheer Muzaffar Khan (509535)</b> — Calibration, Selective Classification &amp; Stats", slide_b))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph("<i>Educational research prototype on MedIMeta Dermatoscopy — not intended for clinical diagnosis.</i>", small_b))
    story.append(PageBreak())

    # Slide 2: Motivation & Reliability Criteria
    story.append(Paragraph("1. Motivation &amp; Reliability Criteria (P08)", slide_h))
    for pt in [
        "• <b>Why raw accuracy fails:</b> MedIMeta Dermatoscopy has 58.3:1 class imbalance (67% benign NV, 1.15% DF) and visually overlapping lesions (MEL vs. NV vs. BKL).",
        "• <b>Silent overconfident errors:</b> Standard CNNs output high confidence even when misclassifying malignant Melanoma.",
        "• <b>Our 3 Reliability Criteria:</b>",
        "&nbsp;&nbsp;&nbsp;1. <b>Difficult-Case Competence:</b> Balanced Accuracy, Macro F1, hard-class recall, paired McNemar tests.",
        "&nbsp;&nbsp;&nbsp;2. <b>Uncertainty &amp; Calibration:</b> ECE, Brier Score, Error-Detection AUROC (Entropy &amp; Epistemic MI).",
        "&nbsp;&nbsp;&nbsp;3. <b>Selective Referral:</b> Abstain on uncertain lesions -> Risk–Coverage curves, AURC, malignant capture rate.",
    ]:
        story.append(Paragraph(pt, slide_b))
    story.append(PageBreak())

    # Slide 3: Dataset & EDA
    story.append(Paragraph("2. MedIMeta Dermatoscopy Dataset &amp; EDA Insights", slide_h))
    img = scaled_image(FIG_DIR / "eda_class_distribution.png", w_avail, 3.6 * inch)
    if img:
        story.append(img)
    story.append(Spacer(1, 0.15 * inch))
    for pt in [
        "• <b>11,720 RGB images (224x224)</b>, 7 classes, 0 nulls, 0 split overlap (train: 10,015 | val: 193 | test: 1,512).",
        "• <b>Key methodological discovery:</b> Official val has only <b>1 DF</b> and <b>3 VASC</b> samples -> motivated using smooth <b>val_loss</b> for checkpoint selection and 1-parameter <b>Temperature Scaling</b>.",
    ]:
        story.append(Paragraph(pt, slide_b))
    story.append(PageBreak())

    # Slide 4: CS320 Baseline CNN
    story.append(Paragraph("3. CS320 Reference Baseline: The Majority-Class Illusion", slide_h))
    cm_b = scaled_image(FIG_DIR / "baseline_cnn_confusion_matrix.png", 5.6 * inch, 4.6 * inch)
    right_txt = [
        Paragraph("• <b>Architecture:</b> Exact CS320 3-block scratch CNN (32->64->128 + GAP + Linear(7)), Adam 1e-3, 20 epochs, no aug.", small_b),
        Paragraph("• <b>Test Accuracy = 66.07%</b>, but <b>Balanced Acc = 30.85%</b> &amp; <b>Macro F1 = 34.61%</b>.", small_b),
        Paragraph("• <b>Severe difficult-class failure:</b> 0% DF recall, 21.5% BCC recall, 25.7% MEL recall (<b>200/264 malignant errors</b>).", small_b),
        Paragraph("• <b>Calibration alone (B0-Cal) fails:</b> Temp Scaling (T=0.95) nudged ECE 0.0546 -> 0.0666 without fixing errors.", small_b),
    ]
    if cm_b:
        t = Table([[cm_b, right_txt]], colWidths=[5.9 * inch, w_avail - 5.9 * inch])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(t)
    story.append(PageBreak())

    # Slide 5: Single-Factor Ablation Ladder
    story.append(Paragraph("4. Controlled Single-Factor Ablation Ladder", slide_h))
    story.append(Paragraph("Each step isolates exactly ONE change on identical MedIMeta splits:", small_b))
    ladder = [
        ["Step", "Single Change Added", "Acc", "Bal Acc", "Macro F1", "MEL Rec", "ECE ↓", "AURC ↓"],
        ["B0", "CS320 Baseline CNN (scratch)", "66.1%", "30.9%", "34.6%", "25.7%", "0.0546", "0.1334"],
        ["S1", "Scratch UncertaintyCNN + Linear Wt", "49.9%", "44.2%", "34.3%", "66.1%", "0.0770", "0.2511"],
        ["R1", "+ Pretrained ResNet-18 (CE, no aug)", "76.4%", "53.8%", "58.0%", "50.3%", "0.0779", "0.0747"],
        ["R2", "+ Dermoscopy Augmentation", "79.8%", "67.3%", "67.9%", "40.4%", "0.0726", "0.0578"],
        ["R3", "R2 + Linear Class Weights (p=1.0)", "77.3%", "74.0%", "70.1%", "71.9%", "0.0587", "0.0754"],
        ["R3s", "R2 + Sqrt Class Weights (p=0.5)", "78.8%", "70.4%", "70.7%", "70.8%", "0.0486", "0.0626"],
        ["Ens", "3-Seed Deep Ensemble (R3s, TS)", "79.7%", "75.7%", "74.6%", "76.6%", "0.0204", "0.0573"],
    ]
    story.append(styled_table(ladder, col_widths=[1.0*inch, 4.1*inch, 1.0*inch, 1.1*inch, 1.2*inch, 1.1*inch, 1.2*inch, 1.1*inch], font_size=10.0))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("• <b>Key Negative Finding (S1):</b> Harsh 58x linear weights on a scratch CNN caused 244 NV->MEL false alarms. Softening to sqrt weights (R3s) on ResNet-18 gave highest val Macro F1 (0.7564) and +30.4 pts MEL recall over R2.", small_b))
    story.append(PageBreak())

    # Slide 6: Uncertainty Method Comparison & Calibration
    story.append(Paragraph("5. Uncertainty Methods &amp; Confidence Calibration", slide_h))
    unc_t = [
        ["Method (Identical R3s + Val Temp Scaling)", "Acc", "Bal Acc", "Macro F1", "ECE ↓", "Brier ↓", "AURC ↓", "Err-AUROC ↑"],
        ["Deterministic Softmax (1 model, TS)", "78.84%", "70.46%", "70.58%", "0.0505", "0.2980", "0.0629", "0.8393"],
        ["MC Dropout (1 model, T=25, TS)", "79.17%", "70.98%", "71.04%", "0.0450", "0.2970", "0.0620", "0.8369 (MI 0.804)"],
        ["Deep Ensemble (3 seeds, TS)", "79.70%", "75.70%", "74.58%", "0.0204", "0.2815", "0.0573", "0.8450"],
    ]
    story.append(styled_table(unc_t, col_widths=[4.4*inch, 1.0*inch, 1.0*inch, 1.1*inch, 1.0*inch, 1.0*inch, 1.0*inch, 1.4*inch], font_size=9.5))
    story.append(Spacer(1, 0.15 * inch))
    rb = scaled_image(FIG_DIR / "abl_r3s_resnet_sqrtw_aug_reliability_before.png", 4.5 * inch, 3.0 * inch)
    ra = scaled_image(FIG_DIR / "abl_r3s_resnet_sqrtw_aug_reliability_after.png", 4.5 * inch, 3.0 * inch)
    if rb and ra:
        p = Table([[rb, ra]], colWidths=[5.9 * inch, 5.9 * inch])
        p.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(p)
    story.append(PageBreak())

    # Slide 7: Selective Classification & Difficult-Case Proof
    story.append(Paragraph("6. Selective Risk &amp; Statistical Difficult-Case Proof", slide_h))
    rc = scaled_image(FIG_DIR / "all_models_risk_coverage.png", 5.8 * inch, 3.6 * inch)
    dc = scaled_image(FIG_DIR / "difficult_case_comparison.png", 5.8 * inch, 3.6 * inch)
    if rc and dc:
        p = Table([[rc, dc]], colWidths=[5.95 * inch, 5.95 * inch])
        p.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(p)
    story.append(Spacer(1, 0.15 * inch))
    for pt in [
        "• <b>hard_6_non_nv (n=603):</b> Accuracy jumped <b>23.88% -> 73.30%</b>; AURC dropped <b>0.7718 -> 0.1068</b> (McNemar +298 net, <b>p = 7.4e-71</b>).",
        "• <b>baseline_failures (n=513):</b> Deep Ensemble correctly fixes <b>341 / 513 (66.5%)</b> of baseline errors.",
        "• <b>Malignant Safety (MEL+BCC):</b> Cuts errors 75% (200 -> 50); at 70% coverage refers 66% (33/50) -> <b>93.6% safe handling</b>.",
    ]:
        story.append(Paragraph(pt, slide_b))
    story.append(PageBreak())

    # Slide 8: Difficult-Case Visual Error Analysis
    story.append(Paragraph("7. Visual Error Analysis: High-Uncertainty vs. Confident Failures", slide_h))
    hu = scaled_image(FIG_DIR / "deep_ensemble_highest_uncertainty_grid.png", 5.8 * inch, 4.7 * inch)
    ce = scaled_image(FIG_DIR / "deep_ensemble_confident_errors_grid.png", 5.8 * inch, 4.7 * inch)
    if hu and ce:
        p = Table([[hu, ce]], colWidths=[5.95 * inch, 5.95 * inch])
        p.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(p)
    story.append(PageBreak())

    # Slide 9: Live Streamlit Demonstration
    story.append(Paragraph("8. Working Interactive Prototype (Streamlit Demo)", slide_h))
    for pt in [
        "• <b>Launch locally:</b> <code>python -m streamlit run app/demo_app.py</code> (pure-PyTorch ResNet-18 fallback; runs on CPU with zero torchvision dependency).",
        "• <b>Tab 1 — Live Skin Lesion Triage:</b> Upload any lesion or pick curated held-out test cases (Clear Nevus, Melanoma, Rare DF, Ambiguous Lesion).",
        "• <b>Side-by-Side Comparison:</b> Watch <b>3-Seed Deep Ensemble</b> vs. <b>CS320 Baseline CNN</b> live on the exact same lesion.",
        "• <b>Interactive Selective Threshold:</b> Slide confidence threshold to see real-time <b>ACCEPT</b> vs. <b>REFER TO DERMATOLOGIST</b> decisions with Entropy &amp; Epistemic MI.",
        "• <b>Tab 2 — Evidence Dashboard:</b> Interactive ablation ladder, uncertainty comparison, McNemar tests, and all report figures.",
    ]:
        story.append(Paragraph(pt, slide_b))
    story.append(PageBreak())

    # Slide 10: Limitations & Conclusion
    story.append(Paragraph("9. Limitations, Lessons Learned &amp; Conclusion", slide_h))
    for pt in [
        "• <b>Methodological rigor caught a real bug:</b> Matching validation &amp; test score types in selective thresholding eliminated deterministic-vs-MC score mismatch.",
        "• <b>Honest limitations:</b> Small official val split (n=193) introduces quantile variance; 17/264 malignant errors still remain unreferred at 70% coverage; 3-model ensemble triples inference compute.",
        "• <b>Takeaway:</b> Combining pretrained features (R1), augmentation (R2), dampened class weights (R3s), Temperature Scaling, and 3-seed ensembling delivers <b>+44.9 pts Balanced Acc</b>, <b>ECE = 0.0204</b>, <b>-57% selective risk</b>, and <b>93.6% malignant safety</b>.",
        "• <b>Thank you!</b> Questions &amp; Live Demo.",
    ]:
        story.append(Paragraph(pt, slide_b))

    doc.build(story, onFirstPage=_slide_footer, onLaterPages=_slide_footer)
    return out_pdf


if __name__ == "__main__":
    rep = build_technical_report_pdf()
    sld = build_presentation_slides_pdf()
    print(f"Generated Technical Report PDF: {rep} ({rep.stat().st_size / 1e6:.2f} MB)")
    print(f"Generated Presentation Slides PDF: {sld} ({sld.stat().st_size / 1e6:.2f} MB)")
