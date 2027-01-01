"""Imagers/imager-1-pro (torchvision ConvNeXt-Base) AI-generated image detector.

Verified checkpoint format (pytorch_model.bin):
  - Dict with keys: state_dict, arch='convnext_base', num_classes=2,
    label_map={0: 'real', 1: 'ai_generated'}, image_size=224,
    normalize={'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
    threshold=0.64
License: Apache 2.0
Domain: AI-generated images (DALL-E 3, Midjourney v6, SDXL, Stable Diffusion 3; Defactify).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image
from pydantic import BaseModel

from app.config import Settings, get_settings
from services.model_manager import get_model_manager

logger = logging.getLogger(__name__)


class ImagerInferenceOutput(BaseModel):
    model_id: str = "Imagers/imager-1-pro"
    model_version: str = "1.0"
    available: bool = False
    ai_probability: Optional[float] = None
    real_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    device: str = "cpu"
    threshold_used: float = 0.64
    threshold_calibrated: bool = False
    tta_used: bool = False
    error: Optional[str] = None


class Imager1ProDetector:
    """Lazy-loaded torchvision ConvNeXt-Base AI-generated image detector."""

    registry_key = "image_imager"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "image_imager"
        self.model_id = "Imagers/imager-1-pro"
        self.weights_path = self.model_dir / "pytorch_model.bin"

    def is_available(self) -> bool:
        return self.weights_path.is_file() and self.weights_path.stat().st_size > 1_000_000

    def _load_model(self):
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        mgr = get_model_manager(self.settings)
        device = mgr.resolve_torch_device()

        ckpt = torch.load(str(self.weights_path), map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            num_classes = int(ckpt.get("num_classes", 2))
            image_size = int(ckpt.get("image_size", 224))
            norm = ckpt.get("normalize") or {}
            mean = norm.get("mean", [0.485, 0.456, 0.406])
            std = norm.get("std", [0.229, 0.224, 0.225])
            threshold = float(ckpt.get("threshold", 0.64))
            label_map = ckpt.get("label_map") or {0: "real", 1: "ai_generated"}
        else:
            sd = ckpt
            num_classes, image_size = 2, 224
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            threshold = 0.64
            label_map = {0: "real", 1: "ai_generated"}

        model = models.convnext_base(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        cleaned = {k.replace("module.", "", 1): v for k, v in sd.items()}
        model.load_state_dict(cleaned, strict=True)
        model.to(device)
        model.eval()

        tf = transforms.Compose(
            [
                transforms.Resize(int(round(image_size * 256 / 224))),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        tta_enabled = bool(ckpt.get("tta", True)) if isinstance(ckpt, dict) else False
        meta: Dict[str, Any] = {"threshold": threshold, "label_map": label_map, "tta": tta_enabled}
        return (model, tf, meta), device

    def predict(self, pil_image: Image.Image, unload_after: bool = False) -> ImagerInferenceOutput:
        if not self.is_available():
            return ImagerInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Imager-1-Pro weights missing at {self.weights_path}. Run scripts/download_models.py --imager.",
            )

        mgr = get_model_manager(self.settings)
        try:
            (model, tf, meta), device = mgr.get_or_load(
                self.registry_key,
                self._load_model,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed loading Imager-1-Pro")
            return ImagerInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Failed loading Imager-1-Pro: {exc}",
            )

        try:
            import torch

            rgb = pil_image.convert("RGB")
            tensor = tf(rgb).unsqueeze(0).to(device)
            use_tta = bool(meta.get("tta", False))
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
                if use_tta:
                    tensor_flip = tf(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)).unsqueeze(0).to(device)
                    probs_flip = torch.softmax(model(tensor_flip), dim=-1).detach().cpu().numpy()[0]
                    probs = 0.5 * (probs + probs_flip)

            # Verified label_map from checkpoint: {0: 'real', 1: 'ai_generated'}
            real_p = float(probs[0])
            ai_p = float(probs[1])
            threshold = float(meta["threshold"])
            pred_label = "AI" if ai_p >= threshold else "Real"

            return ImagerInferenceOutput(
                model_id=self.model_id,
                available=True,
                ai_probability=round(ai_p, 4),
                real_probability=round(real_p, 4),
                predicted_label=pred_label,
                device=device,
                threshold_used=round(threshold, 4),
                threshold_calibrated=False,  # Validated on Defactify, not yet calibrated on user target domain
                tta_used=use_tta,
            )
        except Exception as exc:
            logger.exception("Imager-1-Pro inference error")
            return ImagerInferenceOutput(
                model_id=self.model_id,
                available=True,
                error=f"Imager-1-Pro inference failed: {exc}",
            )
        finally:
            if unload_after:
                mgr.unload(self.registry_key)
