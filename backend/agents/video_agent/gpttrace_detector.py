"""nakas/gpttrace-video-v8 AI-generated video detector (ONNX frames_fp16w).

License: CC BY-SA 4.0
Domain: AI-generated video detection (Sora 2, Veo 3.1, Kling, Wan, Runway, Pika, etc.).
Exact contract from HuggingFace config.json:
  - File: onnx/frames_fp16w.onnx (~604 MB, AUC 0.9825 matching full model)
  - Sampling: 8 consecutive native-fps frames starting at middle + 8 frames at 4 fps centered
  - Preprocessing: resize short side to 448, center crop 448x448, float32 [1, 3, 448, 448] = RGB / 127.5 - 1
  - Primary score: median of the 16 per-frame logits ("higher = more likely AI")
  - Frozen thresholds: served = 2.0797 (<=3% FPR on real banks), balanced = -0.0452 (equal-error point)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np
from pydantic import BaseModel

from app.config import Settings, get_settings
from services.model_manager import get_model_manager

logger = logging.getLogger(__name__)

SERVED_THRESHOLD_LOGIT = 2.0797
BALANCED_THRESHOLD_LOGIT = -0.0452


class GPTTraceVideoOutput(BaseModel):
    model_id: str = "nakas/gpttrace-video-v8"
    model_version: str = "v8-frames-fp16w"
    available: bool = False
    frames_scored: int = 0
    median_logit: Optional[float] = None
    ai_probability: Optional[float] = None
    real_probability: Optional[float] = None
    frame_logits: List[float] = []
    predicted_label: Optional[str] = None
    served_threshold_logit: float = SERVED_THRESHOLD_LOGIT
    balanced_threshold_logit: float = BALANCED_THRESHOLD_LOGIT
    provider: str = "CPUExecutionProvider"
    error: Optional[str] = None


def _short_side_resize_center_crop(rgb: np.ndarray, size: int = 448) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Invalid frame dimensions")
    scale = size / float(min(h, w))
    new_w = max(size, int(round(w * scale)))
    new_h = max(size, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    y0 = (new_h - size) // 2
    x0 = (new_w - size) // 2
    crop = resized[y0 : y0 + size, x0 : x0 + size]
    return crop


def sample_gpttrace_frames(video_path: Path, max_frames: int = 16) -> List[np.ndarray]:
    """Sample 8 consecutive native-fps frames at midpoint + 8 frames at 4 fps centered on clip."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path.name}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0
        if total <= 0:
            # Sequential fallback
            buf: List[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                buf.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(buf) >= 240:
                    break
            if not buf:
                return []
            idxs = np.linspace(0, len(buf) - 1, min(max_frames, len(buf)), dtype=int)
            return [buf[i] for i in idxs]

        mid = total // 2
        # 8 consecutive native-fps frames starting at midpoint
        consec = [min(total - 1, max(0, mid + i)) for i in range(8)]
        # 8 frames at 4 fps centered on midpoint
        step_4fps = max(1, int(round(fps / 4.0)))
        start_4 = mid - (step_4fps * 4)
        sparse = [min(total - 1, max(0, start_4 + i * step_4fps)) for i in range(8)]

        target_indices = sorted(consec + sparse)
        # If caller requests fewer frames (e.g. fast CPU mode), subsample evenly
        if max_frames < len(target_indices):
            pick = np.linspace(0, len(target_indices) - 1, max_frames, dtype=int)
            target_indices = [target_indices[i] for i in pick]

        frames: List[np.ndarray] = []
        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


class GPTTraceVideoDetector:
    """Lazy-loaded ONNX AI-generated video detector (frames_fp16w contract)."""

    registry_key = "video_gpttrace"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "video_gpttrace"
        self.onnx_path = self.model_dir / "onnx" / "frames_fp16w.onnx"

    def is_available(self) -> bool:
        return self.onnx_path.is_file() and self.onnx_path.stat().st_size > 10_000_000

    def _load_session(self):
        import onnxruntime as ort

        mgr = get_model_manager(self.settings)
        providers = mgr.resolve_onnx_providers()
        session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        active = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
        return session, active

    def run_self_probe(self) -> Dict[str, float]:
        """Verify ONNX numerical parity against HuggingFace config.json probe (-3.5531437)."""
        mgr = get_model_manager(self.settings)
        session, _ = mgr.get_or_load(self.registry_key, self._load_session, heavy=True)
        n = 1 * 3 * 448 * 448
        probe = ((np.arange(n, dtype=np.float32) % 251.0) / 125.0 - 1.0).reshape(1, 3, 448, 448)
        in_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name
        out = session.run([out_name], {in_name: probe})[0]
        got = float(np.asarray(out).reshape(-1)[0])
        expected = -3.5531437397003174
        return {"got": round(got, 5), "expected": round(expected, 5), "abs_diff": round(abs(got - expected), 5)}

    def predict(
        self,
        video_path: Path,
        max_frames: Optional[int] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        unload_after: bool = False,
    ) -> GPTTraceVideoOutput:
        if not self.is_available():
            return GPTTraceVideoOutput(
                available=False,
                error=f"GPTTrace v8 ONNX file missing at {self.onnx_path}. Run scripts/download_models.py --gpttrace.",
            )

        mgr = get_model_manager(self.settings)
        try:
            session, provider = mgr.get_or_load(
                self.registry_key,
                self._load_session,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed loading GPTTrace v8 ONNX")
            return GPTTraceVideoOutput(available=False, error=f"GPTTrace ONNX load failed: {exc}")

        use_frames = max_frames if max_frames is not None else (16 if "CUDA" in provider else 8)
        try:
            rgb_frames = sample_gpttrace_frames(video_path, max_frames=use_frames)
            if not rgb_frames:
                return GPTTraceVideoOutput(available=True, error="Zero readable frames sampled from video.")

            in_name = session.get_inputs()[0].name
            out_name = session.get_outputs()[0].name
            logits: List[float] = []
            for idx, rgb in enumerate(rgb_frames):
                crop = _short_side_resize_center_crop(rgb, 448)
                x = (crop.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[np.newaxis, ...]
                out = session.run([out_name], {in_name: x})[0]
                logits.append(round(float(np.asarray(out).reshape(-1)[0]), 4))
                if progress_cb:
                    progress_cb(idx + 1, len(rgb_frames))

            median_logit = float(np.median(logits))
            # Convert logit to sigmoid probability solely as raw uncalibrated display signal
            raw_prob = float(1.0 / (1.0 + np.exp(-np.clip(median_logit, -50.0, 50.0))))
            if median_logit >= SERVED_THRESHOLD_LOGIT:
                pred_label = "AI_GENERATED"
            elif median_logit <= BALANCED_THRESHOLD_LOGIT:
                pred_label = "REAL"
            else:
                pred_label = "BORDERLINE"

            return GPTTraceVideoOutput(
                available=True,
                frames_scored=len(logits),
                median_logit=round(median_logit, 4),
                ai_probability=round(raw_prob, 4),
                real_probability=round(1.0 - raw_prob, 4),
                frame_logits=logits,
                predicted_label=pred_label,
                provider=provider,
            )
        except Exception as exc:
            logger.exception("GPTTrace v8 inference failed")
            return GPTTraceVideoOutput(available=True, error=f"GPTTrace inference failed: {exc}")
        finally:
            if unload_after:
                mgr.unload(self.registry_key)
