"""Frame-by-frame analysis delegating to ImageDetectionAgent and detecting temporal inconsistencies."""
from __future__ import annotations

import shutil
from pathlib import Path
from statistics import mean, pstdev
from typing import List, Tuple

from agents.image_agent.image_agent import ImageDetectionAgent
from agents.video_agent.frame_extractor import ExtractedFrame
from agents.video_agent.schemas import FrameAnalysisItem
from app.config import Settings, get_settings
from app.schemas import ExecutionStatus


def analyze_extracted_frames(
    frames: List[ExtractedFrame],
    image_agent: ImageDetectionAgent,
    investigation_id: str,
    settings: Settings | None = None,
    face_only: bool = False,
) -> Tuple[List[FrameAnalysisItem], dict]:
    settings = settings or get_settings()
    artifacts_dir = settings.uploads_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    items: List[FrameAnalysisItem] = []
    scored_values: List[float] = []
    model_unavailable_count = 0

    for idx, fr in enumerate(frames):
        thumb_name = f"{investigation_id}_vframe_{idx:03d}.png"
        shutil.copy2(fr.image_path, artifacts_dir / thumb_name)

        res = image_agent.analyze_image(
            fr.image_path,
            investigation_id=investigation_id,
            artifact_prefix=f"vf{idx:03d}",
            face_only=face_only,
        )
        details = res.details or {}
        inf = details.get("inference") or {}
        saliency_url = None
        for art in res.artifacts:
            if art.get("type") == "saliency_overlay":
                saliency_url = art.get("url")
                break

        if res.execution_status == ExecutionStatus.MODEL_UNAVAILABLE:
            model_unavailable_count += 1

        fake_p = res.score
        if fake_p is not None:
            scored_values.append(fake_p)

        items.append(
            FrameAnalysisItem(
                frame_index=fr.frame_index,
                timestamp_sec=fr.timestamp_sec,
                timecode=fr.timecode,
                faces_detected=int(details.get("faces_detected", 0)),
                outside_domain=bool(details.get("outside_supported_domain", False)),
                fake_probability=fake_p,
                predicted_label=inf.get("predicted_label"),
                status=res.execution_status.value,
                thumbnail_url=f"/artifacts/{thumb_name}",
                saliency_url=saliency_url,
                note=res.summary,
            )
        )

    inconsistencies: List[str] = []
    stats = {
        "model_unavailable_count": model_unavailable_count,
        "scored_count": len(scored_values),
        "min": round(min(scored_values), 4) if scored_values else None,
        "max": round(max(scored_values), 4) if scored_values else None,
        "std": round(pstdev(scored_values), 4) if len(scored_values) > 1 else (0.0 if scored_values else None),
        "mean_uncalibrated": round(mean(scored_values), 4) if scored_values else None,
    }

    if scored_values and len(scored_values) >= 2:
        spread = max(scored_values) - min(scored_values)
        if spread >= 0.35:
            inconsistencies.append(
                f"Large frame-level score spread ({min(scored_values):.2f} to {max(scored_values):.2f}; delta={spread:.2f}), "
                "indicating localized or intermittent facial anomalies across timestamps."
            )
        labels = {it.predicted_label for it in items if it.predicted_label and not it.outside_domain}
        if len(labels) > 1:
            inconsistencies.append(
                "Sampled frames flip between Real and Fake classifications across timestamps."
            )

    face_counts = [it.faces_detected for it in items]
    if any(c == 0 for c in face_counts) and any(c > 0 for c in face_counts):
        inconsistencies.append("Face visibility varies across sampled timestamps (some frames lack frontal faces).")

    return items, {**stats, "inconsistency_reasons": inconsistencies}
