"""Video Detection Agent coordinator (Agent 2).

Integrates TWO DISTINCT specialist video detectors (never blindly merged):
1. FTIMSDeepFake/deepfake-video-detector (ONNX: EfficientNet-B4 + Bi-LSTM w/ attention)
   - Task: Facial manipulation / deepfake face-swap video (FaceForensics++ C23)
2. nakas/gpttrace-video-v8 (ONNX: frames_fp16w, PE-Core-L/14, CC BY-SA 4.0)
   - Task: AI-generated video (Sora 2, Veo 3.1, Kling, Wan, Runway, Pika, etc.)

Plus efficient frame sampling, progress reporting, screen-recording awareness,
and frame-level EfficientNet-B0 FF++ C23 saliency evidence.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agents.image_agent.image_agent import ImageDetectionAgent
from agents.video_agent.frame_analyzer import analyze_extracted_frames
from agents.video_agent.frame_extractor import extract_sampled_frames
from agents.video_agent.ftims_video_detector import FTIMSVideoDetector
from agents.video_agent.gpttrace_detector import GPTTraceVideoDetector
from agents.video_agent.schemas import VideoAnalysisResult
from agents.video_agent.video_utils import inspect_video_properties
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso

logger = logging.getLogger(__name__)


def _detect_screen_recording_indicators(props: Dict[str, Any], file_name: str) -> List[str]:
    """Identify screen-recording characteristics purely as contextual notes (NEVER as proof of fakery)."""
    notes: List[str] = []
    name_low = (file_name or "").lower()
    if any(tok in name_low for tok in ("screen", "record", "obs", "bandicam", "capture", "screencast", "zoom")):
        notes.append("Filename suggests possible screen recording or video capture; do not treat capture artifacts as manipulation.")
    w = int(props.get("width") or 0)
    h = int(props.get("height") or 0)
    fps = float(props.get("fps") or 0.0)
    if (w, h) in {(1920, 1080), (1366, 768), (2560, 1440), (1280, 720), (1440, 900), (1600, 900)} and fps in {15.0, 20.0, 30.0, 60.0}:
        notes.append(f"Standard desktop resolution/FPS ({w}x{h} @ {fps:g} fps) compatible with screen capture or streaming export.")
    return notes


class VideoDetectionAgent:
    """Specialist Agent 2: Separate facial-deepfake and AI-generated video detection."""

    agent_id = "video"
    agent_name = "Video & Synchronization"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.image_agent = ImageDetectionAgent(self.settings)
        self.ftims_detector = FTIMSVideoDetector(self.settings)
        self.gpttrace_detector = GPTTraceVideoDetector(self.settings)

    def analyze_video(
        self,
        video_path: Path,
        investigation_id: str = "standalone",
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "FTIMSDeepFake (face deepfake) and GPTTrace v8 (AI-generated video) solve DIFFERENT tasks and are NOT averaged together.",
            "Screen recordings, re-encodes, and messaging-app compression degrade quality and are NEVER proof of manipulation by themselves.",
            "Dedicated lip-sync (SyncNet/AV-HuBERT) checkpoint is not bundled in this local build.",
        ]

        try:
            props = inspect_video_properties(video_path)
        except Exception as exc:
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=f"Video inspection failed: {exc}",
                limitations=limitations,
                error=str(exc),
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        dur = float(props.get("duration_sec") or 0.0)
        warnings: List[str] = []
        screen_notes = _detect_screen_recording_indicators(props, video_path.name)
        warnings.extend(screen_notes)

        # Efficient adaptive frame sampling for long vs short videos
        max_frames = int(self.settings.video_max_frames)
        if dur > 120:
            sample_fps = max(0.1, max_frames / dur)
            warnings.append(f"Long video ({dur:.1f}s): adaptively sampled {max_frames} evenly spaced frames (~{sample_fps:.2f} fps) for efficiency.")
        elif dur > 30:
            sample_fps = min(self.settings.video_sample_fps, max(0.25, max_frames / dur))
        else:
            sample_fps = max(self.settings.video_sample_fps, 0.5)

        if dur < 0.5:
            warnings.append(f"Very short video ({dur:.2f}s); temporal analysis reliability is reduced.")

        temp_dir = self.settings.uploads_dir / "temporary" / f"{investigation_id}_frames"
        models_used: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []
        frame_items = []
        stats: Dict[str, Any] = {"min": None, "max": None, "std": None, "mean_uncalibrated": None, "inconsistency_reasons": [], "model_unavailable_count": 0}
        ftims_res = None
        gpttrace_res = None

        try:
            extracted = extract_sampled_frames(
                video_path,
                temp_dir,
                sample_fps=sample_fps,
                max_frames=max_frames,
            )
            if not extracted:
                return AgentResultRecord(
                    investigation_id=investigation_id,
                    agent_id=self.agent_id,
                    agent_name=self.agent_name,
                    execution_status=ExecutionStatus.FAILED,
                    applicable=True,
                    finding_status=FindingSeverity.INCONCLUSIVE,
                    score=None,
                    summary="No readable video frames could be extracted (file may be corrupted or unsupported codec).",
                    limitations=limitations,
                    error="Zero frames decoded from video stream.",
                    started_at=started,
                    completed_at=utc_now_iso(),
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )

            models_used.append(
                {
                    "model": "OpenCV VideoCapture",
                    "task": "frame_sampling",
                    "status": "Executed",
                    "detail": f"Sampled {len(extracted)} frames ({dur:.1f}s @ ~{sample_fps:.2f} fps)",
                }
            )
            if progress_cb:
                progress_cb("frames_extracted", len(extracted), len(extracted))

            # 1) FTIMSDeepFake Video Detector (face deepfake temporal Bi-LSTM)
            frame_paths = [f.image_path for f in extracted]
            if self.ftims_detector.is_available():
                ftims_res = self.ftims_detector.predict_frames(frame_paths, unload_after=True)
                if ftims_res.available and ftims_res.fake_probability is not None:
                    models_used.append(
                        {
                            "model": ftims_res.model_id,
                            "task": "face_deepfake_video",
                            "version": ftims_res.model_version,
                            "status": "Executed",
                            "provider": ftims_res.provider,
                            "detail": f"{ftims_res.predicted_label} (raw FAKE={ftims_res.fake_probability:.4f}, {ftims_res.faces_used} face frames)",
                        }
                    )
                    evidence.append(
                        {
                            "detector": ftims_res.model_id,
                            "task": "face_deepfake_video",
                            "predicted_class": ftims_res.predicted_label,
                            "raw_score": ftims_res.fake_probability,
                            "raw_logit": ftims_res.raw_logit,
                            "faces_used": ftims_res.faces_used,
                            "calibrated_confidence": None,
                        }
                    )
                else:
                    models_used.append(
                        {
                            "model": ftims_res.model_id,
                            "task": "face_deepfake_video",
                            "status": "Outside Domain" if ftims_res.outside_domain else "Error",
                            "detail": ftims_res.error or "No score produced",
                        }
                    )
                    if ftims_res.error:
                        warnings.append(ftims_res.error)
            else:
                models_used.append(
                    {
                        "model": self.ftims_detector.model_id,
                        "task": "face_deepfake_video",
                        "status": "Model Unavailable",
                        "detail": "Run scripts/download_models.py --video-ftims",
                    }
                )

            # 2) GPTTrace Video Detector v8 (AI-generated video, optional)
            if self.gpttrace_detector.is_available():
                gpttrace_res = self.gpttrace_detector.predict(
                    video_path,
                    progress_cb=(lambda i, n: progress_cb("gpttrace", i, n)) if progress_cb else None,
                    unload_after=True,
                )
                if gpttrace_res.available and gpttrace_res.median_logit is not None:
                    models_used.append(
                        {
                            "model": gpttrace_res.model_id,
                            "task": "ai_generated_video",
                            "version": gpttrace_res.model_version,
                            "status": "Executed",
                            "provider": gpttrace_res.provider,
                            "detail": f"{gpttrace_res.predicted_label} (median_logit={gpttrace_res.median_logit:.3f}, {gpttrace_res.frames_scored} frames)",
                        }
                    )
                    evidence.append(
                        {
                            "detector": gpttrace_res.model_id,
                            "task": "ai_generated_video",
                            "predicted_class": gpttrace_res.predicted_label,
                            "raw_score": gpttrace_res.ai_probability,
                            "median_logit": gpttrace_res.median_logit,
                            "served_threshold_logit": gpttrace_res.served_threshold_logit,
                            "balanced_threshold_logit": gpttrace_res.balanced_threshold_logit,
                            "calibrated_confidence": None,
                        }
                    )
                elif gpttrace_res.error:
                    warnings.append(gpttrace_res.error)
            else:
                models_used.append(
                    {
                        "model": self.gpttrace_detector.model_id,
                        "task": "ai_generated_video",
                        "status": "Optional (Not Installed)",
                        "detail": "Run scripts/download_models.py --gpttrace to enable AI video detection",
                    }
                )

            # 3) Per-frame EfficientNet-B0 face saliency (face_only=True so we don't re-run Imager/Smaug on every video frame!)
            frame_items, stats = analyze_extracted_frames(
                extracted,
                self.image_agent,
                investigation_id=investigation_id,
                settings=self.settings,
                face_only=True,
            )
            models_used.append(
                {
                    "model": "Xicor9/efficientnet-b0-ffpp-c23",
                    "task": "frame_face_saliency",
                    "status": "Executed" if stats["model_unavailable_count"] < len(frame_items) else "Model Unavailable",
                    "detail": f"Scored {stats.get('scored_count', 0)}/{len(frame_items)} frames for face artifacts",
                }
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Decision logic keeping FTIMS, GPTTrace, and frame scores separate
        # ------------------------------------------------------------------
        inconsistencies = list(stats.get("inconsistency_reasons", []))
        scored_frames = [f for f in frame_items if f.fake_probability is not None]
        ftims_flagged = bool(ftims_res and ftims_res.fake_probability is not None and ftims_res.fake_probability >= 0.65)
        ftims_real = bool(ftims_res and ftims_res.fake_probability is not None and ftims_res.fake_probability <= 0.35)
        gpt_flagged = bool(gpttrace_res and gpttrace_res.predicted_label == "AI_GENERATED")
        gpt_real = bool(gpttrace_res and gpttrace_res.predicted_label == "REAL")
        frame_flagged_count = sum(1 for f in scored_frames if (f.fake_probability or 0.0) >= 0.70)

        any_exec = bool(evidence) or bool(scored_frames)
        if not any_exec:
            exec_status = (
                ExecutionStatus.COMPLETED
                if (self.ftims_detector.is_available() or self.image_agent.detector.is_available())
                else ExecutionStatus.MODEL_UNAVAILABLE
            )
            finding_status = FindingSeverity.INCONCLUSIVE
            rep_score = None
            pred_class = "NO_FACES_OR_UNSUPPORTED"
            summary = f"Sampled {len(frame_items)} frames ({dur:.1f}s); no frontal faces detected and no AI-video model produced a verdict."
        else:
            exec_status = ExecutionStatus.COMPLETED
            summary_parts: List[str] = []
            if ftims_res and ftims_res.fake_probability is not None:
                summary_parts.append(f"FTIMS face-deepfake={ftims_res.predicted_label} ({ftims_res.fake_probability:.2%})")
            if gpttrace_res and gpttrace_res.median_logit is not None:
                summary_parts.append(f"GPTTrace AI-video={gpttrace_res.predicted_label} (logit {gpttrace_res.median_logit:.2f})")
            if scored_frames:
                summary_parts.append(f"FF++ frame saliency peak={stats['max']:.2%} ({frame_flagged_count}/{len(scored_frames)} frames >=70%)")

            # Report conflict transparently when specialists disagree
            if (ftims_flagged and gpt_real) or (gpt_flagged and ftims_real):
                warnings.append("Video specialists disagreed (face deepfake vs AI-generated video); reported separately.")

            if gpt_flagged or ftims_flagged or frame_flagged_count >= 2:
                finding_status = FindingSeverity.SUSPICIOUS
                pred_class = "AI_GENERATED_VIDEO" if gpt_flagged else "FACE_DEEPFAKE_VIDEO"
                cand = [ev["raw_score"] for ev in evidence if ev.get("raw_score") is not None]
                if stats.get("max") is not None:
                    cand.append(float(stats["max"]))
                rep_score = max(cand) if cand else None
            elif (ftims_real or gpt_real) and not ftims_flagged and not gpt_flagged and frame_flagged_count == 0:
                finding_status = FindingSeverity.VERIFIED
                pred_class = "REAL"
                cand = [ev["raw_score"] for ev in evidence if ev.get("raw_score") is not None]
                rep_score = min(cand) if cand else stats.get("max")
            else:
                finding_status = FindingSeverity.INCONCLUSIVE
                pred_class = "INCONCLUSIVE"
                rep_score = (
                    ftims_res.fake_probability
                    if (ftims_res and ftims_res.fake_probability is not None)
                    else stats.get("max")
                )

            summary = f"Video analysis ({dur:.1f}s, {len(frame_items)} frames): " + "; ".join(summary_parts) + "."

        analysis = VideoAnalysisResult(
            valid_video=True,
            width=int(props["width"]),
            height=int(props["height"]),
            fps=float(props["fps"]),
            total_frames=int(props["total_frames"]),
            duration_sec=dur,
            sampled_count=len(frame_items),
            sample_fps=round(sample_fps, 3),
            frames=frame_items,
            inconsistencies_detected=bool(inconsistencies),
            inconsistency_reasons=inconsistencies,
            frame_score_min=stats.get("min"),
            frame_score_max=stats.get("max"),
            frame_score_std=stats.get("std"),
            frame_score_mean_uncalibrated=stats.get("mean_uncalibrated"),
            warnings=warnings,
            limitations=limitations,
        )
        details = analysis.model_dump()
        details["ftims_video_detector"] = ftims_res.model_dump() if ftims_res else None
        details["gpttrace_video_detector"] = gpttrace_res.model_dump() if gpttrace_res else None
        details["screen_recording_indicators"] = screen_notes
        details["separate_task_evidence"] = evidence

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=exec_status,
            applicable=True,
            finding_status=finding_status,
            score=rep_score,
            raw_score=rep_score,
            calibrated_confidence=None,
            predicted_class=pred_class,
            summary=summary,
            evidence=evidence,
            models_used=models_used,
            details=details,
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
