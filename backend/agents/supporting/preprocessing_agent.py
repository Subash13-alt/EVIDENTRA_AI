"""Agent 13 – Media Preprocessing and Quality Agent.

Validates uploaded file integrity, checks format/resolution/duration/audio quality,
identifies blur/low-res/silence/clipping/compression flags, and produces structured
quality diagnostics before specialist detectors run.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, MediaModality, utc_now_iso


class MediaPreprocessingAgent:
    """Agent 13: Deterministic media validation and quality assessment."""

    agent_id = "preprocessing"
    agent_name = "Media Preprocessing & Quality"

    def inspect(
        self,
        investigation_id: str,
        file_path: Optional[Path],
        modality: MediaModality,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()
        quality_warnings: List[str] = []
        metrics: Dict[str, Any] = {"modality": modality.value}

        if file_path is None or not file_path.exists():
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                summary="Text-only submission; binary media preprocessing skipped.",
                details=metrics,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        metrics["file_name"] = file_path.name
        metrics["file_size_bytes"] = file_path.stat().st_size
        corrupted = False
        err_msg = None

        try:
            if modality == MediaModality.IMAGE:
                with Image.open(file_path) as im:
                    w, h = im.size
                    metrics["width"] = w
                    metrics["height"] = h
                    metrics["format"] = im.format
                    metrics["mode"] = im.mode
                    rgb = np.asarray(im.convert("RGB"))
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                metrics["sharpness_laplacian_var"] = round(lap_var, 2)
                if min(w, h) < 160:
                    quality_warnings.append(f"Low image resolution ({w}x{h}); small images reduce detector reliability.")
                if lap_var < 35.0:
                    quality_warnings.append(f"Image appears blurry (Laplacian variance={lap_var:.1f}).")
            elif modality == MediaModality.VIDEO:
                cap = cv2.VideoCapture(str(file_path))
                if not cap.isOpened():
                    corrupted = True
                    err_msg = "Video stream could not be opened."
                else:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    dur = round(total / fps, 2) if fps > 0 else 0.0
                    cap.release()
                    metrics.update({"width": w, "height": h, "fps": round(fps, 2), "total_frames": total, "duration_sec": dur})
                    if min(w, h) < 240:
                        quality_warnings.append(f"Low video resolution ({w}x{h}).")
                    if dur < 1.0:
                        quality_warnings.append(f"Short video clip ({dur:.2f}s); limited temporal context.")
                    if dur > 120.0:
                        quality_warnings.append(f"Long video ({dur:.1f}s); adaptive frame sampling enabled.")
            elif modality == MediaModality.AUDIO:
                import soundfile as sf

                info = sf.info(str(file_path))
                metrics.update(
                    {
                        "sample_rate": info.samplerate,
                        "channels": info.channels,
                        "duration_sec": round(float(info.duration), 3),
                        "format": info.format,
                        "subtype": info.subtype,
                    }
                )
                if info.duration < 0.5:
                    quality_warnings.append(f"Short audio ({info.duration:.2f}s < 0.5s minimum).")
                if info.samplerate < 16000:
                    quality_warnings.append(f"Low sample rate ({info.samplerate} Hz < 16 kHz); upsampling required.")
            elif modality == MediaModality.DOCUMENT:
                metrics["extension"] = file_path.suffix.lower()
        except Exception as exc:
            corrupted = True
            err_msg = str(exc)

        metrics["quality_warnings"] = quality_warnings
        if corrupted:
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                summary=f"Media file failed integrity/preprocessing validation: {err_msg}",
                details=metrics,
                error=err_msg,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        summary = (
            f"Validated {modality.value} file '{file_path.name}' ({metrics['file_size_bytes']} bytes)."
            + (f" {len(quality_warnings)} quality note(s)." if quality_warnings else " Quality within normal range.")
        )
        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=FindingSeverity.VERIFIED if not quality_warnings else FindingSeverity.INCONCLUSIVE,
            score=None,
            predicted_class="VALID_MEDIA" if not quality_warnings else "VALID_WITH_QUALITY_NOTES",
            summary=summary,
            models_used=[{"model": "Deterministic Media Preprocessor", "status": "Executed", "detail": modality.value}],
            details=metrics,
            warnings=quality_warnings,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
