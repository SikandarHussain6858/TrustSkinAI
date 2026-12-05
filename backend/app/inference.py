"""Inference engine for TrustSkin AI: 3-Seed Deep Ensemble, CS320 Baseline CNN, and Grad-CAM."""

from __future__ import annotations

import base64
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.cm as cm

# Ensure `src/` is importable whether running from repo root or inside Docker (/app)
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
for candidate in [REPO_ROOT / "src", BACKEND_DIR / "src"]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from trustskin.data import DEFAULT_CLASS_NAMES, build_transforms
from trustskin.models import BaselineCNN, ResNet18MC
from trustskin.uncertainty import mutual_information, predictive_entropy
from trustskin.utils import get_device

SHORT_CODES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
MALIGNANT_INDICES = {0, 2}

ENSEMBLE_SPECS = [
    ("abl_r3s_resnet_sqrtw_aug_best.pt", 1.1405),
    ("r3s_seed43_best.pt", 1.2377),
    ("r3s_seed44_best.pt", 1.1245),
]
BASELINE_CKPT = "baseline_cnn_best.pt"


def _resolve_checkpoint(filename: str, checkpoints_dir: Path, hf_repo: str | None) -> Path | None:
    """Locate checkpoint locally or download it from Hugging Face Hub if `HF_MODEL_REPO` is set."""
    local_path = checkpoints_dir / filename
    if local_path.exists():
        return local_path
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=hf_repo,
                filename=filename,
                cache_dir=str(checkpoints_dir / ".hf_cache"),
            )
            return Path(downloaded)
        except Exception as exc:
            print(f"[TrustSkinEngine] Failed to download {filename} from {hf_repo}: {exc}")
    return None


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class TrustSkinEngine:
    """Holds loaded PyTorch models and runs calibrated ensemble + Grad-CAM inference."""

    def __init__(
        self,
        checkpoints_dir: str | Path | None = None,
        hf_model_repo: str | None = None,
    ) -> None:
        self.device = get_device(os.getenv("TRUSTSKIN_DEVICE", "auto"))
        default_ckpt_dir = REPO_ROOT / "checkpoints"
        if not default_ckpt_dir.exists():
            default_ckpt_dir = BACKEND_DIR / "checkpoints"
        self.checkpoints_dir = Path(checkpoints_dir) if checkpoints_dir else Path(
            os.getenv("CHECKPOINTS_DIR", str(default_ckpt_dir))
        )
        self.hf_model_repo = hf_model_repo or os.getenv("HF_MODEL_REPO") or None
        self.transform = build_transforms(
            image_size=224,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            augment=False,
        )

        self.ensemble_members: list[tuple[ResNet18MC, float]] = []
        self.ensemble_loaded = True
        for ckpt_name, temp in ENSEMBLE_SPECS:
            model = ResNet18MC(num_classes=7, dropout_p=0.3, pretrained=False).to(self.device)
            ckpt_path = _resolve_checkpoint(ckpt_name, self.checkpoints_dir, self.hf_model_repo)
            if ckpt_path is not None and ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                self.ensemble_loaded = False
            model.eval()
            self.ensemble_members.append((model, temp))

        self.baseline_model = BaselineCNN(in_channels=3, num_classes=7).to(self.device)
        base_path = _resolve_checkpoint(BASELINE_CKPT, self.checkpoints_dir, self.hf_model_repo)
        self.baseline_loaded = False
        if base_path is not None and base_path.exists():
            ckpt = torch.load(base_path, map_location=self.device, weights_only=False)
            self.baseline_model.load_state_dict(ckpt["model_state_dict"])
            self.baseline_loaded = True
        self.baseline_model.eval()

    def _compute_gradcam_overlay(
        self,
        rgb_image: Image.Image,
        x_tensor: torch.Tensor,
        target_class: int,
    ) -> str:
        """Compute Grad-CAM on backbone.layer4 of primary R3s ResNet-18 and blend over RGB lesion."""
        model = self.ensemble_members[0][0]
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

        acts = activations[0][0]  # (C, H, W)
        grads = gradients[0][0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_max = float(cam_np.max())
        if cam_max > 1e-8:
            cam_np = cam_np / cam_max

        # Resize heatmap to 224x224 and blend with original image
        cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
        cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0
        heatmap_rgb = (cm.inferno(cam_norm)[..., :3] * 255.0).astype(np.uint8)

        orig_224 = np.asarray(rgb_image.resize((224, 224), Image.BILINEAR), dtype=np.float32)
        blended = np.clip(0.55 * orig_224 + 0.45 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return _pil_to_base64_png(Image.fromarray(blended))

    @staticmethod
    def _format_prediction(
        model_name: str,
        mean_probs: np.ndarray,
        epistemic_mi_val: float,
    ) -> dict:
        pred_idx = int(np.argmax(mean_probs))
        probs_list = [
            {
                "class_idx": i,
                "code": SHORT_CODES[i],
                "name": DEFAULT_CLASS_NAMES[i],
                "probability": round(float(mean_probs[i]), 6),
                "is_malignant": i in MALIGNANT_INDICES,
            }
            for i in range(7)
        ]
        probs_list.sort(key=lambda item: item["probability"], reverse=True)
        return {
            "model_name": model_name,
            "pred_idx": pred_idx,
            "pred_code": SHORT_CODES[pred_idx],
            "pred_name": DEFAULT_CLASS_NAMES[pred_idx],
            "is_malignant": pred_idx in MALIGNANT_INDICES,
            "confidence": round(float(mean_probs[pred_idx]), 6),
            "entropy": round(float(predictive_entropy(mean_probs)), 6),
            "epistemic_mi": round(float(epistemic_mi_val), 6),
            "probabilities": probs_list,
        }

    def predict(
        self,
        image: Image.Image,
        compare_baseline: bool = True,
        include_gradcam: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        x = self.transform(rgb).unsqueeze(0).to(self.device)

        member_probs = []
        with torch.no_grad():
            for model, temp in self.ensemble_members:
                logits = model(x) / float(temp)
                member_probs.append(F.softmax(logits, dim=-1).cpu().numpy())

        stack = np.stack(member_probs, axis=0)  # (3, 1, 7)
        ens_mean = np.mean(stack, axis=0)[0]
        ens_mi = float(mutual_information(stack)[0])
        ens_pred = self._format_prediction("TrustSkin AI — 3-Seed Deep Ensemble (Calibrated)", ens_mean, ens_mi)

        base_pred = None
        if compare_baseline:
            with torch.no_grad():
                base_logits = self.baseline_model(x)
                base_probs = F.softmax(base_logits, dim=-1).cpu().numpy()[0]
            base_pred = self._format_prediction("CS320 Reference Baseline CNN (Scratch)", base_probs, 0.0)

        gradcam_b64 = None
        if include_gradcam:
            gradcam_b64 = self._compute_gradcam_overlay(rgb, x, ens_pred["pred_idx"])

        orig_b64 = _pil_to_base64_png(rgb.resize((224, 224), Image.BILINEAR))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "ensemble": ens_pred,
            "baseline": base_pred,
            "gradcam_overlay_base64": gradcam_b64,
            "original_preview_base64": orig_b64,
            "inference_ms": elapsed_ms,
            "weights_loaded": bool(self.ensemble_loaded and (self.baseline_loaded or not compare_baseline)),
        }
