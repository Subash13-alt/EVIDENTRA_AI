"""FTIMSDeepFake/deepfake-video-detector (EfficientNet-B4 + Bi-LSTM with Attention ONNX).

License: Research / Education only (non-commercial; trained on FaceForensics++ C23).
Domain: Facial deepfake video detection (16 aligned 224x224 face crops).
Files:
  - backbone.onnx (66.8 MB): EfficientNet-B4 feature extractor over face crops
  - temporal.onnx (7.6 MB): Bi-LSTM + attention over 16 frame features -> FAKE logit
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel

from agents.image_agent.face_detection import crop_face_with_margin, detect_faces
from app.config import Settings, get_settings
from services.model_manager import get_model_manager

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FTIMSVideoOutput(BaseModel):
    model_id: str = "FTIMSDeepFake/deepfake-video-detector"
    model_version: str = "ffpp-c23"
    available: bool = False
    faces_used: int = 0
    frames_sampled: int = 0
    raw_logit: Optional[float] = None
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    provider: str = "CPUExecutionProvider"
    threshold_used: float = 0.50
    threshold_calibrated: bool = False
    outside_domain: bool = False
    error: Optional[str] = None


class FTIMSVideoDetector:
    """Lazy-loaded ONNX EfficientNet-B4 + Bi-LSTM face-deepfake video detector."""

    registry_key = "video_ftims"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "video_ftims"
        self.backbone_path = self.model_dir / "backbone.onnx"
        self.temporal_path = self.model_dir / "temporal.onnx"
        self.config = self._load_config()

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
            self.backbone_path.is_file()
            and self.backbone_path.stat().st_size > 1_000_000
            and self.temporal_path.is_file()
            and self.temporal_path.stat().st_size > 100_000
        )

    def _load_sessions(self):
        import onnxruntime as ort

        mgr = get_model_manager(self.settings)
        providers = mgr.resolve_onnx_providers()
        backbone = ort.InferenceSession(str(self.backbone_path), providers=providers)
        temporal = ort.InferenceSession(str(self.temporal_path), providers=providers)
        active = backbone.get_providers()[0] if backbone.get_providers() else "CPUExecutionProvider"
        return (backbone, temporal), active

    @staticmethod
    def _preprocess_crop(pil_crop: Image.Image, size: int = 224) -> np.ndarray:
        resized = pil_crop.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(arr, (2, 0, 1))  # CHW

    def predict_frames(self, frame_paths: List[Path], unload_after: bool = False) -> FTIMSVideoOutput:
        if not self.is_available():
            return FTIMSVideoOutput(
                available=False,
                error=f"FTIMS video ONNX files missing at {self.model_dir}. Run scripts/download_models.py --video-ftims.",
            )
        if not frame_paths:
            return FTIMSVideoOutput(available=True, outside_domain=True, error="No frames provided.")

        crops: List[np.ndarray] = []
        for fp in frame_paths:
            try:
                bgr = cv2.imread(str(fp))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                faces = detect_faces(pil)
                if not faces:
                    continue
                # Pick largest face box
                largest = max(faces, key=lambda b: b.w * b.h)
                face_crop, _ = crop_face_with_margin(pil, largest, margin_ratio=0.25)
                crops.append(self._preprocess_crop(face_crop, 224))
            except Exception as exc:
                logger.debug("Skipping frame %s in FTIMS detector: %s", fp, exc)

        if len(crops) < 2:
            return FTIMSVideoOutput(
                available=True,
                frames_sampled=len(frame_paths),
                faces_used=len(crops),
                outside_domain=True,
                error=f"Insufficient face detections ({len(crops)} face frame(s); need >=2 for temporal sequence).",
            )

        # Normalize sequence length to 16 by uniform sampling/repeating
        target_len = 16
        if len(crops) >= target_len:
            idxs = np.linspace(0, len(crops) - 1, target_len, dtype=int)
            seq = [crops[i] for i in idxs]
        else:
            idxs = np.linspace(0, len(crops) - 1, target_len, dtype=int)
            seq = [crops[i] for i in idxs]

        mgr = get_model_manager(self.settings)
        try:
            (backbone, temporal), provider = mgr.get_or_load(
                self.registry_key,
                self._load_sessions,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed loading FTIMS video ONNX sessions")
            return FTIMSVideoOutput(available=False, error=f"ONNX load failed: {exc}")

        try:
            bb_in = backbone.get_inputs()[0]
            bb_in_name = bb_in.name
            bb_out_name = backbone.get_outputs()[0].name
            bb_shape = bb_in.shape  # e.g. [batch, 3, 224, 224] or [1, 3, 224, 224]

            seq_arr = np.stack(seq, axis=0).astype(np.float32)  # [16, 3, 224, 224]
            static_batch_1 = isinstance(bb_shape[0], int) and bb_shape[0] == 1
            if static_batch_1:
                feat_list = []
                for i in range(seq_arr.shape[0]):
                    f_out = backbone.run([bb_out_name], {bb_in_name: seq_arr[i : i + 1]})[0]
                    feat_list.append(np.asarray(f_out, dtype=np.float32).reshape(1, -1))
                feats = np.concatenate(feat_list, axis=0)  # [16, F]
            else:
                feats = np.asarray(backbone.run([bb_out_name], {bb_in_name: seq_arr})[0], dtype=np.float32)
                feats = feats.reshape(target_len, -1)

            temp_in = temporal.get_inputs()[0]
            temp_in_name = temp_in.name
            temp_out_name = temporal.get_outputs()[0].name
            # Expected shape [1, 16, F]
            temp_input = feats[np.newaxis, :, :] if len(temp_in.shape) == 3 else feats
            t_out = np.asarray(temporal.run([temp_out_name], {temp_in_name: temp_input})[0], dtype=np.float32)

            if t_out.size == 1:
                raw_logit = float(t_out.reshape(-1)[0])
                # Sigmoid positive polarity: FAKE (per model card: "returns the FAKE logit")
                polarity = str(self.config.get("sigmoid_positive_label", "FAKE")).upper()
                sig = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -50.0, 50.0))))
                fake_p = sig if polarity == "FAKE" else 1.0 - sig
                real_p = 1.0 - fake_p
            else:
                probs = np.exp(t_out.reshape(-1) - np.max(t_out))
                probs = probs / np.sum(probs)
                real_p = float(probs[0])
                fake_p = float(probs[1])
                raw_logit = float(t_out.reshape(-1)[1] - t_out.reshape(-1)[0])

            threshold = float(self.config.get("calibrated_threshold", 0.50))
            calibrated = bool(self.config.get("threshold_calibrated", False))
            pred_label = "FAKE" if fake_p >= threshold else "REAL"

            return FTIMSVideoOutput(
                available=True,
                faces_used=len(crops),
                frames_sampled=len(frame_paths),
                raw_logit=round(raw_logit, 4),
                fake_probability=round(fake_p, 4),
                real_probability=round(real_p, 4),
                predicted_label=pred_label,
                provider=provider,
                threshold_used=threshold,
                threshold_calibrated=calibrated,
            )
        except Exception as exc:
            logger.exception("FTIMS video ONNX inference failed")
            return FTIMSVideoOutput(
                available=True,
                faces_used=len(crops),
                frames_sampled=len(frame_paths),
                error=f"FTIMS video inference failed: {exc}",
            )
        finally:
            if unload_after:
                mgr.unload(self.registry_key)
