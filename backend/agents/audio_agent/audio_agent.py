"""Audio Detection Agent coordinator."""
from __future__ import annotations

import time
from pathlib import Path
from statistics import mean
from typing import Optional

import numpy as np

from agents.audio_agent.audio_utils import compute_waveform_envelope, load_audio_mono
from agents.audio_agent.detector import DeepfakeAudioONNXDetector
from agents.audio_agent.schemas import AudioAnalysisResult
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso


class AudioDetectionAgent:
    """Specialist Agent 3: Synthetic speech / voice-cloning detection via ONNX Wav2Vec2-XLS-R."""

    agent_id = "audio"
    agent_name = "Audio Forensics"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.detector = DeepfakeAudioONNXDetector(self.settings)

    def analyze_audio(self, audio_path: Path, investigation_id: str = "standalone") -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "Model FTIMSDeepFake/deepfake-audio-detector (w2v2.onnx) was trained on ASVspoof 2019 LA.",
            "Accuracy may degrade on newer neural codecs, heavy background noise, music, or extreme messaging compression.",
            "Research and educational use only (non-commercial); treat scores as investigative signals, not definitive proof.",
        ]
        target_sr = int(self.detector.config.get("sample_rate", 16000))
        min_dur = float(self.detector.config.get("min_duration_seconds", 0.5))

        try:
            waveform, orig_sr, orig_ch = load_audio_mono(
                audio_path,
                target_sr=target_sr,
                ffmpeg_path=self.settings.ffmpeg_path,
            )
        except Exception as exc:
            return AgentResultRecord(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=f"Audio decoding failed: {exc}",
                limitations=limitations,
                error=str(exc),
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        duration_sec = round(len(waveform) / float(target_sr), 3) if target_sr > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(waveform)))) if len(waveform) else 0.0
        peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
        envelope = compute_waveform_envelope(waveform, bins=48)

        warnings: list[str] = []
        unsupported = False
        condition_note = "Audio duration and signal amplitude within supported inference range."

        if duration_sec < min_dur:
            unsupported = True
            condition_note = f"Audio is too short ({duration_sec}s < {min_dur}s minimum) for reliable Wav2Vec2 inference."
            warnings.append(condition_note)
        elif rms < 1e-4:
            unsupported = True
            condition_note = "Audio track appears near-silent (RMS < 1e-4); no speech signal available for verification."
            warnings.append(condition_note)

        if unsupported:
            analysis = AudioAnalysisResult(
                valid_audio=True,
                format_name=audio_path.suffix.lstrip(".").upper(),
                original_sample_rate=orig_sr,
                target_sample_rate=target_sr,
                channels=orig_ch,
                duration_sec=duration_sec,
                rms_level=round(rms, 6),
                peak_level=round(peak, 6),
                waveform_envelope=envelope,
                unsupported_condition=True,
                condition_note=condition_note,
                model_available=self.detector.is_available(),
                warnings=warnings,
                limitations=limitations,
            )
            return AgentResultRecord(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.COMPLETED,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=condition_note,
                models_used=[{"model": self.detector.model_id, "status": "Skipped (Unsupported Audio Condition)", "detail": condition_note}],
                details=analysis.model_dump(),
                warnings=warnings,
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        available, err, provider, chunks = self.detector.predict(waveform, sample_rate=target_sr)
        if not available:
            warnings.append(err or "ONNX audio model unavailable locally.")
            analysis = AudioAnalysisResult(
                valid_audio=True,
                format_name=audio_path.suffix.lstrip(".").upper(),
                original_sample_rate=orig_sr,
                target_sample_rate=target_sr,
                channels=orig_ch,
                duration_sec=duration_sec,
                rms_level=round(rms, 6),
                peak_level=round(peak, 6),
                waveform_envelope=envelope,
                unsupported_condition=False,
                condition_note=condition_note,
                model_available=False,
                execution_provider=provider,
                warnings=warnings,
                limitations=limitations,
            )
            return AgentResultRecord(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.MODEL_UNAVAILABLE,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=(
                    f"Audio decoded ({duration_sec}s, {orig_sr} Hz -> 16 kHz mono), "
                    f"but ONNX detector '{self.detector.model_id}' is unavailable locally."
                ),
                models_used=[{"model": self.detector.model_id, "status": "Model Unavailable", "detail": err or "Missing ONNX weights"}],
                details=analysis.model_dump(),
                warnings=warnings,
                limitations=limitations,
                error=err,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        if err or not chunks:
            return AgentResultRecord(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=err or "ONNX inference produced no chunk predictions.",
                limitations=limitations,
                error=err,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        fake_p = round(mean(c.fake_probability for c in chunks), 4)
        real_p = round(mean(c.real_probability for c in chunks), 4)
        pred_label = "FAKE" if fake_p >= 0.5 else "REAL"

        if fake_p >= 0.72:
            finding_status = FindingSeverity.SUSPICIOUS
            summary = f"Audio chunks show spoofed/synthetic speech signatures (mean raw FAKE score {fake_p:.2%} across {len(chunks)} window(s))."
        elif fake_p <= 0.35:
            finding_status = FindingSeverity.VERIFIED
            summary = f"Audio aligns with bona fide speech patterns (mean raw REAL score {real_p:.2%} across {len(chunks)} window(s))."
        else:
            finding_status = FindingSeverity.INCONCLUSIVE
            summary = f"Audio prediction is borderline/inconclusive (FAKE {fake_p:.2%}, REAL {real_p:.2%})."

        # Detect heavy clipping / low-SNR noise characteristics (NEVER proof of fakery!)
        clipped_ratio = float(np.mean(np.abs(waveform) >= 0.98)) if len(waveform) else 0.0
        noise_floor = float(np.percentile(np.abs(waveform), 15)) if len(waveform) else 0.0
        if clipped_ratio > 0.02:
            warnings.append(f"Audio shows amplitude clipping ({clipped_ratio:.1%} samples >=0.98); clipping can distort spoof scores.")
        if rms > 1e-4 and (noise_floor / max(rms, 1e-6)) > 0.45:
            warnings.append("Elevated background noise floor detected; noisy genuine recordings must NOT be classified fake on noise alone.")
            if finding_status == FindingSeverity.SUSPICIOUS and fake_p < 0.85:
                finding_status = FindingSeverity.INCONCLUSIVE
                summary += " Downgraded to INCONCLUSIVE due to elevated noise floor."

        analysis = AudioAnalysisResult(
            valid_audio=True,
            format_name=audio_path.suffix.lstrip(".").upper(),
            original_sample_rate=orig_sr,
            target_sample_rate=target_sr,
            channels=orig_ch,
            duration_sec=duration_sec,
            rms_level=round(rms, 6),
            peak_level=round(peak, 6),
            waveform_envelope=envelope,
            unsupported_condition=False,
            condition_note=condition_note,
            model_available=True,
            execution_provider=provider,
            chunks=chunks,
            fake_probability=fake_p,
            real_probability=real_p,
            predicted_label=pred_label,
            warnings=warnings,
            limitations=limitations,
        )
        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding_status,
            score=fake_p,
            raw_score=fake_p,
            calibrated_confidence=None,
            predicted_class=pred_label,
            summary=summary,
            evidence=[{"detector": self.detector.model_id, "chunks": len(chunks), "mean_raw_fake": fake_p, "clipped_ratio": round(clipped_ratio, 4)}],
            models_used=[
                {
                    "model": self.detector.model_id,
                    "status": "Executed",
                    "provider": provider,
                    "detail": f"{pred_label} (FAKE={fake_p:.4f}, REAL={real_p:.4f})",
                }
            ],
            details=analysis.model_dump(),
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
