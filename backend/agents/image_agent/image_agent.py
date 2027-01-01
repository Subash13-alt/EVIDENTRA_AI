"""Image Detection Agent coordinator (Agent 1).

Evaluates THREE specialist models INDEPENDENTLY (never blindly averaging scores):
1. Imagers/imager-1-pro (ConvNeXt-Base, Apache 2.0) — AI-generated image detection
2. abacusai/Smaug-AI-Image-Detector (EmbeddingGemma-2, Apache 2.0) — AI-generated image detection (optional)
3. Xicor9/efficientnet-b0-ffpp-c23 (PyTorch, Academic/FF++) — Facial manipulation detection ONLY (when face detected)

AI-generated image detection and facial manipulation detection are reported separately.
Sequential lazy loading via ModelManager respects 6 GB VRAM / 16 GB RAM budget.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from agents.image_agent.detector import EfficientNetFFPPDetector
from agents.image_agent.face_detection import crop_face_with_margin, detect_faces
from agents.image_agent.image_utils import validate_and_load_image
from agents.image_agent.imager_detector import Imager1ProDetector
from agents.image_agent.schemas import ImageAnalysisResult
from agents.image_agent.smaug_detector import SmaugImageDetector
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso

logger = logging.getLogger(__name__)


class ImageDetectionAgent:
    """Specialist Agent 1: Independent AI-generation and face-manipulation analysis."""

    agent_id = "image"
    agent_name = "Image Forensics"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.detector = EfficientNetFFPPDetector(self.settings)  # Face manipulation (FF++ C23)
        self.imager_detector = Imager1ProDetector(self.settings)  # AI-generated image (Defactify)
        self.smaug_detector = SmaugImageDetector(self.settings)  # AI-generated image (optional EmbeddingGemma-2)

    def analyze_image(
        self,
        image_path: Path,
        investigation_id: str = "standalone",
        artifact_prefix: str = "image",
        face_only: bool = False,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "No detector provides universal AI-image detection; unseen generators or heavy editing may evade detection.",
            "AI-generated image detectors (Imager-1-Pro, Smaug) and facial manipulation detector (EfficientNet-B0 FF++ C23) address DISTINCT tasks and are NOT averaged together.",
            "Academic/research demonstration use; raw model scores are uncalibrated signals unless explicitly validated on target domain.",
        ]

        try:
            pil_img, meta = validate_and_load_image(image_path)
        except Exception as exc:
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=f"Image validation failed: {exc}",
                limitations=limitations,
                error=str(exc),
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        faces = detect_faces(pil_img)
        warnings: List[str] = []
        artifacts: List[Dict[str, Any]] = []
        models_used: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []

        # ------------------------------------------------------------------
        # 1) Face Manipulation Detection (Xicor9/efficientnet-b0-ffpp-c23)
        # ------------------------------------------------------------------
        outside_domain = len(faces) == 0
        if outside_domain:
            domain_note = (
                "No frontal face detected. Facial manipulation model (EfficientNet-B0 FF++ C23) "
                "is outside its supported domain and was skipped for face scoring."
            )
            target_crop = pil_img
        else:
            domain_note = f"Detected {len(faces)} face region(s); running FF++ C23 face manipulation detector on primary face crop."
            target_crop, _ = crop_face_with_margin(pil_img, faces[0])
            annotated_path = self.settings.uploads_dir / "artifacts" / f"{investigation_id}_{artifact_prefix}_facebox.png"
            try:
                rgb = np.array(pil_img).copy()
                for idx, fb in enumerate(faces):
                    color = (56, 198, 232) if idx == 0 else (226, 169, 59)
                    cv2.rectangle(rgb, (fb.x, fb.y), (fb.x + fb.w, fb.y + fb.h), color, 2)
                annotated_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(annotated_path)
                artifacts.append(
                    {
                        "type": "face_detection",
                        "label": "Detected face region(s)",
                        "url": f"/artifacts/{annotated_path.name}",
                    }
                )
            except Exception as exc:
                logger.warning("Failed to save facebox artifact: %s", exc)

        overlay_path = self.settings.uploads_dir / "artifacts" / f"{investigation_id}_{artifact_prefix}_saliency.png"
        inference = self.detector.predict(
            target_crop,
            overlay_out_path=None if outside_domain else overlay_path,
        )

        if inference.overlay_path:
            artifacts.append(
                {
                    "type": "saliency_overlay",
                    "label": "Input-gradient saliency overlay (EfficientNet-B0 FF++ C23)",
                    "url": f"/artifacts/{Path(inference.overlay_path).name}",
                }
            )

        models_used.append(
            {
                "model": inference.model_id,
                "task": "face_manipulation",
                "status": (
                    "Model Unavailable"
                    if not inference.available
                    else "Skipped (No Face)"
                    if outside_domain
                    else "Executed"
                ),
                "device": inference.device,
                "detail": (
                    inference.error
                    if not inference.available
                    else "No frontal face detected"
                    if outside_domain
                    else f"Predicted {inference.predicted_label} (raw Fake={inference.fake_probability:.4f}, Real={inference.real_probability:.4f})"
                ),
            }
        )
        models_used.append(
            {
                "model": "OpenCV HaarCascade",
                "task": "face_detection",
                "status": "Executed",
                "detail": f"{len(faces)} face(s) detected",
            }
        )

        if not outside_domain and inference.available and inference.fake_probability is not None:
            evidence.append(
                {
                    "detector": inference.model_id,
                    "task": "face_manipulation",
                    "predicted_class": inference.predicted_label,
                    "raw_score": inference.fake_probability,
                    "calibrated_confidence": None,
                    "domain_note": "FaceForensics++ C23 face manipulation only",
                }
            )

        # ------------------------------------------------------------------
        # 2) AI-Generated Image Detection (Imagers/imager-1-pro, independent)
        # ------------------------------------------------------------------
        imager_res = None
        if not face_only:
            imager_res = self.imager_detector.predict(pil_img, unload_after=False)
            if imager_res.available and imager_res.ai_probability is not None:
                models_used.append(
                    {
                        "model": imager_res.model_id,
                        "task": "ai_generated_image",
                        "version": imager_res.model_version,
                        "status": "Executed",
                        "device": imager_res.device,
                        "detail": f"Predicted {imager_res.predicted_label} (raw AI={imager_res.ai_probability:.4f}, Real={imager_res.real_probability:.4f})",
                    }
                )
                evidence.append(
                    {
                        "detector": imager_res.model_id,
                        "task": "ai_generated_image",
                        "predicted_class": imager_res.predicted_label,
                        "raw_score": imager_res.ai_probability,
                        "threshold_used": imager_res.threshold_used,
                        "calibrated_confidence": imager_res.ai_probability if imager_res.threshold_calibrated else None,
                        "domain_note": "DALL-E 3 / Midjourney v6 / SDXL / SD3 (Defactify)",
                    }
                )
            else:
                models_used.append(
                    {
                        "model": imager_res.model_id,
                        "task": "ai_generated_image",
                        "status": "Model Unavailable",
                        "detail": imager_res.error or "Not installed",
                    }
                )
                warnings.append(imager_res.error or "Imager-1-Pro not installed locally.")

        # ------------------------------------------------------------------
        # 3) AI-Generated Image Detection (Smaug, optional independent)
        # ------------------------------------------------------------------
        smaug_res = None
        if not face_only:
            if self.smaug_detector.is_available():
                smaug_res = self.smaug_detector.predict(pil_img, unload_after=True)
                if smaug_res.available and smaug_res.ai_probability is not None:
                    models_used.append(
                        {
                            "model": smaug_res.model_id,
                            "task": "ai_generated_image",
                            "version": smaug_res.model_version,
                            "status": "Executed",
                            "device": smaug_res.device,
                            "detail": f"Predicted {smaug_res.predicted_label} (raw AI={smaug_res.ai_probability:.4f}, crops={smaug_res.crops_used})",
                        }
                    )
                    evidence.append(
                        {
                            "detector": smaug_res.model_id,
                            "task": "ai_generated_image",
                            "predicted_class": smaug_res.predicted_label,
                            "raw_score": smaug_res.ai_probability,
                            "threshold_used": smaug_res.threshold_used,
                            "calibrated_confidence": smaug_res.ai_probability if smaug_res.threshold_calibrated else None,
                            "domain_note": f"General AI-generated image ({smaug_res.crops_used} native 528px crop(s))",
                        }
                    )
                else:
                    warnings.append(smaug_res.error or "Smaug inference failed.")
            else:
                models_used.append(
                    {
                        "model": self.smaug_detector.model_id,
                        "task": "ai_generated_image",
                        "status": "Optional (Not Installed)",
                        "detail": "Run scripts/download_models.py --smaug to enable",
                    }
                )

        # ------------------------------------------------------------------
        # Independent evidence interpretation (NO blind averaging!)
        # ------------------------------------------------------------------
        any_model_ran = bool(evidence)
        if not any_model_ran:
            any_installed = inference.available or (imager_res is not None and imager_res.available)
            exec_status = ExecutionStatus.COMPLETED if any_installed else ExecutionStatus.MODEL_UNAVAILABLE
            finding_status = FindingSeverity.INCONCLUSIVE
            score_out = None
            pred_class = "OUTSIDE_DOMAIN" if outside_domain and any_installed else "MODEL_UNAVAILABLE"
            summary = (
                f"Image validated ({meta['width']}x{meta['height']} {meta['file_format']}, {len(faces)} face(s)), "
                + (
                    "but no frontal face was detected and no AI-generation detector was available."
                    if any_installed
                    else "but no image detector weights are available locally."
                )
            )
        else:
            # Determine separate task verdicts using EACH detector's own threshold (NO cross-domain clearing!)
            ai_flags: List[str] = []
            ai_uncertain: List[str] = []
            ai_real: List[str] = []
            for ev in evidence:
                if ev["task"] == "ai_generated_image":
                    sc = float(ev["raw_score"])
                    thr = float(ev.get("threshold_used") or 0.50)
                    if sc >= thr:
                        ai_flags.append(f"{ev['detector']}={sc:.2%} (thr {thr:.2f})")
                    elif sc <= 0.35:
                        ai_real.append(f"{ev['detector']}={sc:.2%}")
                    else:
                        ai_uncertain.append(f"{ev['detector']}={sc:.2%}")

            face_ev = next((ev for ev in evidence if ev["task"] == "face_manipulation"), None)
            face_score = float(face_ev["raw_score"]) if face_ev else None
            face_pred = str(face_ev.get("predicted_class") or "") if face_ev else ""
            # FF++ face manipulation: >=0.70 strong flag, 0.50-0.699 or predicted Fake = moderate/borderline flag
            face_strong_flag = face_score is not None and face_score >= 0.70
            face_moderate_flag = face_score is not None and (face_score >= 0.50 or face_pred.lower() == "fake")
            face_real = face_score is not None and face_score <= 0.30

            parts: List[str] = []
            if ai_flags:
                parts.append(f"AI-generation flagged ({', '.join(ai_flags)})")
            elif ai_uncertain:
                parts.append(f"AI-generation uncertain ({', '.join(ai_uncertain)})")
            elif ai_real:
                parts.append(f"AI-generation low ({', '.join(ai_real)})")
            if face_ev:
                parts.append(f"FF++ face manipulation={face_pred or 'Scored'} (raw Fake={face_score:.2%})")
            elif outside_domain:
                parts.append("No frontal face detected (face manipulation detector skipped)")

            # Detect genuine disagreements within or across distinct forensic domains
            ai_disagree = bool(ai_flags and ai_real) or bool(ai_uncertain and ai_real)
            cross_domain_disagree = bool(
                (ai_flags and face_real)
                or (ai_real and face_moderate_flag)
                or (ai_uncertain and face_real)
            )
            if ai_disagree or cross_domain_disagree:
                warnings.append(
                    "Independent image detectors disagreed across AI-generation and/or face-manipulation domains; "
                    "scores are preserved separately and never averaged or allowed to cancel each other out."
                )

            # Domain-safe classification:
            # 1. AI detector crossing its own threshold ALWAYS flags AI_GENERATED (face detector cannot clear it).
            # 2. Strong FF++ face flag (>=0.70) without contradicting AI-real verdict flags FACE_MANIPULATED.
            # 3. Cross-domain conflict (e.g., AI=Real while FF++ predicts Fake at 68.27% as in EVD-3A49AB6B)
            #    MUST return INCONCLUSIVE — never silently return Likely Authentic!
            # 4. Within-domain AI disagreement or uncertain AI score MUST return INCONCLUSIVE — never REAL!
            if ai_flags:
                finding_status = FindingSeverity.SUSPICIOUS
                pred_class = "AI_GENERATED"
                trig_scores = [
                    float(ev["raw_score"])
                    for ev in evidence
                    if ev["task"] == "ai_generated_image" and float(ev["raw_score"]) >= float(ev.get("threshold_used") or 0.50)
                ]
                score_out = max(trig_scores) if trig_scores else evidence[0]["raw_score"]
            elif face_strong_flag and not ai_real:
                finding_status = FindingSeverity.SUSPICIOUS
                pred_class = "FACE_MANIPULATED"
                score_out = face_score
            elif cross_domain_disagree and face_moderate_flag and ai_real:
                finding_status = FindingSeverity.INCONCLUSIVE
                pred_class = "DOMAIN_CONFLICT"
                score_out = face_score
            elif ai_uncertain or (face_moderate_flag and not face_only) or (face_only and face_moderate_flag):
                finding_status = FindingSeverity.INCONCLUSIVE
                pred_class = "INCONCLUSIVE"
                score_out = max(float(ev["raw_score"]) for ev in evidence)
            elif (ai_real and not ai_flags and not ai_uncertain and not face_moderate_flag) or (face_only and face_real):
                finding_status = FindingSeverity.VERIFIED
                pred_class = "REAL"
                ai_ev_scores = [float(ev["raw_score"]) for ev in evidence if ev["task"] == "ai_generated_image"]
                score_out = max(ai_ev_scores) if ai_ev_scores else (face_score if face_score is not None else evidence[0]["raw_score"])
            else:
                finding_status = FindingSeverity.INCONCLUSIVE
                pred_class = "INCONCLUSIVE"
                score_out = max(float(ev["raw_score"]) for ev in evidence) if evidence else None

            summary = f"Independent image analysis ({meta['width']}x{meta['height']} {meta['file_format']}): " + "; ".join(parts) + "."

        analysis = ImageAnalysisResult(
            valid_image=True,
            width=int(meta["width"]),
            height=int(meta["height"]),
            color_mode=str(meta["color_mode"]),
            file_format=str(meta["file_format"]),
            faces_detected=len(faces),
            face_boxes=faces,
            outside_supported_domain=outside_domain,
            domain_note=domain_note,
            inference=inference,
            warnings=warnings,
            limitations=limitations,
            metadata_saved=meta,
        )
        details = analysis.model_dump()
        details["imager_1_pro"] = imager_res.model_dump() if imager_res else None
        details["smaug_ai_detector"] = smaug_res.model_dump() if smaug_res else None
        details["separate_task_evidence"] = evidence
        details["note_no_blind_averaging"] = "AI-generated image detection and face-manipulation detection scores are strictly separated."

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=(
                ExecutionStatus.MODEL_UNAVAILABLE if not any_model_ran and not inference.available else ExecutionStatus.COMPLETED
            ),
            applicable=True,
            finding_status=finding_status,
            score=score_out,
            raw_score=score_out,
            calibrated_confidence=None,
            predicted_class=pred_class,
            summary=summary,
            evidence=evidence,
            models_used=models_used,
            details=details,
            warnings=warnings,
            limitations=limitations,
            artifacts=artifacts,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
