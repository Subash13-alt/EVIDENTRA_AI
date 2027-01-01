"""Pretrained Xicor9/efficientnet-b0-ffpp-c23 detector with real saliency overlay."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from agents.image_agent.preprocessing import preprocess_face_pil
from agents.image_agent.schemas import ImageInferenceOutput
from app.config import Settings, get_settings
from services.model_loader import get_model_loader

logger = logging.getLogger(__name__)


class EfficientNetFFPPDetector:
    """Loads Xicor9/efficientnet-b0-ffpp-c23 locally and runs calibrated face-crop inference."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "image"
        self.config = self._load_config()
        self.model_id = self.config.get("model_id", "Xicor9/efficientnet-b0-ffpp-c23")
        self.weights_path = self.model_dir / self.config.get("weights_file", "efficientnet_b0_ffpp_c23.pth")

    def _load_config(self) -> Dict[str, Any]:
        cfg_file = self.model_dir / "model_config.json"
        if cfg_file.exists():
            try:
                return json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def is_available(self) -> bool:
        return self.weights_path.is_file() and self.weights_path.stat().st_size > 0

    def _build_and_load_model(self):
        try:
            from torchvision import models
        except Exception as exc:
            raise RuntimeError(f"torchvision unavailable or incompatible with installed PyTorch: {exc}") from exc

        loader = get_model_loader()
        device = loader.resolve_torch_device()

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

        checkpoint = torch.load(str(self.weights_path), map_location=device)
        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            elif "model_state_dict" in checkpoint:
                checkpoint = checkpoint["model_state_dict"]
        # Strip optional DataParallel 'module.' prefix
        cleaned = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}
        model.load_state_dict(cleaned, strict=True)
        model.to(device)
        model.eval()
        return model, device

    def predict(
        self,
        face_image: Image.Image,
        overlay_out_path: Optional[Path] = None,
    ) -> ImageInferenceOutput:
        if not self.is_available():
            return ImageInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Model weights missing at {self.weights_path}. Run scripts/download_models.py --image.",
            )

        loader = get_model_loader()
        try:
            model, device = loader.get_or_load(
                f"image:{self.weights_path}",
                self._build_and_load_model,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed to load EfficientNet-B0 FF++ model")
            return ImageInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Failed to load model: {exc}",
            )

        norm_cfg = self.config.get("normalization", {})
        input_size = tuple(self.config.get("input_size", [224, 224]))
        tensor = preprocess_face_pil(
            face_image,
            target_size=(int(input_size[0]), int(input_size[1])),
            mean=norm_cfg.get("mean"),
            std=norm_cfg.get("std"),
        ).to(device)

        tensor.requires_grad_(True)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]

        label_map = self.config.get("label_mapping", {"0": "Real", "1": "Fake"})
        real_prob = float(probs[0])
        fake_prob = float(probs[1])
        pred_idx = int(np.argmax(probs))
        pred_label = label_map.get(str(pred_idx), "Fake" if pred_idx == 1 else "Real")

        saved_overlay: Optional[str] = None
        if overlay_out_path is not None:
            try:
                # Real input-gradient saliency map for the predicted class
                model.zero_grad()
                logits[0, pred_idx].backward()
                grad = tensor.grad.detach().abs().max(dim=1)[0].squeeze(0).cpu().numpy()
                if grad.max() > 0:
                    grad = grad / grad.max()
                heat = np.uint8(255 * grad)
                heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
                heat_rgb = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
                base_resized = np.asarray(face_image.resize((heat_rgb.shape[1], heat_rgb.shape[0])), dtype=np.uint8)
                blended = cv2.addWeighted(base_resized, 0.6, heat_rgb, 0.4, 0)
                overlay_out_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(blended).save(overlay_out_path)
                saved_overlay = str(overlay_out_path)
            except Exception as exc:
                logger.warning("Could not generate saliency overlay: %s", exc)

        return ImageInferenceOutput(
            model_id=self.model_id,
            available=True,
            real_probability=round(real_prob, 4),
            fake_probability=round(fake_prob, 4),
            predicted_label=pred_label,
            device=device,
            overlay_path=saved_overlay,
        )
