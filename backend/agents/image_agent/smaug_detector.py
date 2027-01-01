"""abacusai/Smaug-AI-Image-Detector wrapper (EmbeddingGemma-2 vision-only fine-tune).

License: Apache 2.0
Domain: AI-generated image detection across modern generators and real-world photography.
Uses native-resolution 528x528 crops (crops=1 on CPU for speed, crops=3 on CUDA for full accuracy).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image
from pydantic import BaseModel

from app.config import Settings, get_settings
from services.model_manager import get_model_manager

logger = logging.getLogger(__name__)


class SmaugInferenceOutput(BaseModel):
    model_id: str = "abacusai/Smaug-AI-Image-Detector"
    model_version: str = "2026.1"
    available: bool = False
    ai_probability: Optional[float] = None
    real_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    crops_used: int = 1
    device: str = "cpu"
    threshold_used: float = 0.50
    threshold_calibrated: bool = False
    error: Optional[str] = None


class SmaugImageDetector:
    """Lazy-loaded wrapper for abacusai/Smaug-AI-Image-Detector."""

    registry_key = "image_smaug"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "image_smaug"
        self.config = self._load_config()
        self.model_id = "abacusai/Smaug-AI-Image-Detector"

    def _load_config(self) -> Dict[str, Any]:
        cfg_file = self.model_dir / "model_config.json"
        if cfg_file.exists():
            try:
                return json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def is_available(self) -> bool:
        return (
            (self.model_dir / "model.safetensors").is_file()
            and (self.model_dir / "model.safetensors").stat().st_size > 1_000_000
            and (self.model_dir / "smaug_image_detect.py").is_file()
        )

    def _load_model(self):
        mgr = get_model_manager(self.settings)
        device = mgr.resolve_torch_device()
        model_path_str = str(self.model_dir.resolve())
        if model_path_str not in sys.path:
            sys.path.insert(0, model_path_str)
        from smaug_image_detect import SmaugImageDetect  # type: ignore

        detector = SmaugImageDetect.from_pretrained(model_path_str, device=device)
        return detector, device

    def predict(self, pil_image: Image.Image, crops: Optional[int] = None, unload_after: bool = False) -> SmaugInferenceOutput:
        if not self.is_available():
            return SmaugInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Smaug weights not found at {self.model_dir}. Run scripts/download_models.py --smaug.",
            )

        mgr = get_model_manager(self.settings)
        try:
            detector, device = mgr.get_or_load(
                self.registry_key,
                self._load_model,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed loading Smaug-AI-Image-Detector")
            return SmaugInferenceOutput(
                model_id=self.model_id,
                available=False,
                error=f"Failed loading Smaug detector: {exc}",
            )

        use_crops = crops if crops is not None else (3 if device == "cuda" else 1)
        try:
            rgb = pil_image.convert("RGB")
            prob = float(detector(rgb, crops=use_crops))
            prob = max(0.0, min(1.0, prob))
            threshold = float(self.config.get("calibrated_threshold", 0.50))
            calibrated = bool(self.config.get("threshold_calibrated", False))
            pred_label = "AI" if prob >= threshold else "Real"
            return SmaugInferenceOutput(
                model_id=self.model_id,
                available=True,
                ai_probability=round(prob, 4),
                real_probability=round(1.0 - prob, 4),
                predicted_label=pred_label,
                crops_used=use_crops,
                device=device,
                threshold_used=threshold,
                threshold_calibrated=calibrated,
            )
        except Exception as exc:
            logger.exception("Smaug inference failed")
            return SmaugInferenceOutput(
                model_id=self.model_id,
                available=True,
                error=f"Smaug inference failed: {exc}",
            )
        finally:
            if unload_after:
                mgr.unload(self.registry_key)
