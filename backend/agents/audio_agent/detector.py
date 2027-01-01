"""ONNX Runtime inference for FTIMSDeepFake/deepfake-audio-detector (w2v2/w2v2.onnx)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agents.audio_agent.preprocessing import chunk_and_preprocess
from agents.audio_agent.schemas import AudioChunkScore
from app.config import Settings, get_settings
from services.model_loader import get_model_loader

logger = logging.getLogger(__name__)


class DeepfakeAudioONNXDetector:
    """Runs FTIMSDeepFake/deepfake-audio-detector ONNX model with CPU fallback."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "audio"
        self.config = self._load_config()
        self.model_id = self.config.get("model_id", "FTIMSDeepFake/deepfake-audio-detector")
        self.onnx_path = self.model_dir / self.config.get("onnx_file", "w2v2/w2v2.onnx")
        self.data_path = self.model_dir / self.config.get("external_data_file", "w2v2/w2v2.onnx.data")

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
            self.onnx_path.is_file()
            and self.onnx_path.stat().st_size > 0
            and self.data_path.is_file()
            and self.data_path.stat().st_size > 0
        )

    def _load_session(self):
        import onnxruntime as ort

        loader = get_model_loader()
        providers = loader.resolve_onnx_providers()
        session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        active_provider = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
        return session, active_provider

    def predict(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
    ) -> Tuple[bool, Optional[str], str, List[AudioChunkScore]]:
        """Run chunked ONNX inference.

        Returns (available, error_message, execution_provider, chunk_scores).
        """
        if not self.is_available():
            return (
                False,
                f"Audio ONNX model or external weights missing ({self.onnx_path} / {self.data_path}). Run scripts/download_models.py --audio.",
                "CPUExecutionProvider",
                [],
            )

        loader = get_model_loader()
        try:
            session, active_provider = loader.get_or_load(
                f"audio:{self.onnx_path}",
                self._load_session,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed to initialize ONNX audio session")
            return False, f"ONNX Runtime initialization failed: {exc}", "CPUExecutionProvider", []

        input_name = session.get_inputs()[0].name if session.get_inputs() else self.config.get("input_name", "input_values")
        output_name = session.get_outputs()[0].name if session.get_outputs() else self.config.get("output_name", "logits")
        label_map = self.config.get("label_mapping", {"0": "REAL", "1": "FAKE"})
        chunk_secs = float(self.config.get("chunk_seconds", 10.0))

        chunks = chunk_and_preprocess(waveform, sample_rate=sample_rate, chunk_seconds=chunk_secs)
        if not chunks:
            return True, "Audio duration too short for chunked inference.", active_provider, []

        results: List[AudioChunkScore] = []
        for idx, (start_s, end_s, inp) in enumerate(chunks):
            outputs = session.run([output_name], {input_name: inp})
            logits = np.asarray(outputs[0], dtype=np.float32)
            last_dim = logits.shape[-1] if logits.ndim >= 1 else 1
            if last_dim == 1:
                # Single binary logit (shape [batch, 1]) -> sigmoid activation
                raw_logit = float(logits.reshape(-1)[0])
                # Clip to avoid overflow in exp
                sig = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -50.0, 50.0))))
                # Configurable polarity via model_config.json ("sigmoid_positive_label": "FAKE" | "REAL")
                pos_label = str(self.config.get("sigmoid_positive_label", "FAKE")).upper()
                if pos_label == "REAL":
                    real_p = sig
                    fake_p = 1.0 - sig
                else:
                    fake_p = sig
                    real_p = 1.0 - sig
                pred_label = "FAKE" if fake_p >= 0.5 else "REAL"
            else:
                exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = exp / np.sum(exp, axis=-1, keepdims=True)
                real_p = float(probs[0][0])
                fake_p = float(probs[0][1])
                pred_idx = int(np.argmax(probs[0]))
                pred_label = label_map.get(str(pred_idx), "FAKE" if pred_idx == 1 else "REAL")
            results.append(
                AudioChunkScore(
                    chunk_index=idx,
                    start_sec=start_s,
                    end_sec=end_s,
                    real_probability=round(real_p, 4),
                    fake_probability=round(fake_p, 4),
                    predicted_label=pred_label,
                )
            )
        return True, None, active_provider, results
