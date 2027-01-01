"""Agent 10 – Suspicious Activity and Anomaly Detection Agent.

Detects unusual media, compression, transcoding, metadata, and cross-agent patterns.
STRICT RULE: An anomaly is NEVER automatically proof of manipulation or fakery!
Explicitly separates screen-recording/re-encoding indicators from forensic anomalies.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso


class AnomalyDetectionAgent:
    """Agent 10: Deterministic anomaly & inconsistency inspector (never marks anomaly = fake)."""

    agent_id = "anomaly"
    agent_name = "Anomaly Detection"

    def analyze(
        self,
        investigation_id: str,
        agent_results: Dict[str, AgentResultRecord],
        preprocessing_info: Dict[str, Any] | None = None,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        anomalies: List[Dict[str, str]] = []
        benign_indicators: List[str] = []

        # 1) Metadata / C2PA observations
        meta_rec = agent_results.get("metadata")
        if meta_rec and meta_rec.details:
            c2pa = str(meta_rec.details.get("c2pa_status") or "")
            if c2pa == "INVALID":
                anomalies.append(
                    {
                        "category": "provenance_integrity",
                        "severity": "high",
                        "description": "Embedded C2PA credential failed cryptographic validation (file modified after signing).",
                    }
                )
            elif c2pa in {"MISSING", "UNKNOWN", "UNAVAILABLE"}:
                benign_indicators.append(f"C2PA status={c2pa} (missing or unavailable credentials are NOT a manipulation anomaly).")
            for note in meta_rec.details.get("metadata_anomalies", []):
                if "post-processing" in note.lower() or "transcoding" in note.lower():
                    benign_indicators.append(note)

        # 2) Video screen-recording / frame inconsistency checks
        vid_rec = agent_results.get("video")
        if vid_rec and vid_rec.details:
            sr_notes = vid_rec.details.get("screen_recording_indicators") or []
            for s in sr_notes:
                benign_indicators.append(f"Screen-recording/export characteristic: {s}")
            if vid_rec.details.get("inconsistencies_detected"):
                for reason in vid_rec.details.get("inconsistency_reasons", []):
                    anomalies.append(
                        {
                            "category": "temporal_inconsistency",
                            "severity": "medium",
                            "description": reason,
                        }
                    )

        # 3) Audio signal anomalies (clipping / noise)
        aud_rec = agent_results.get("audio")
        if aud_rec and aud_rec.warnings:
            for w in aud_rec.warnings:
                if "clipping" in w.lower() or "noise floor" in w.lower():
                    anomalies.append(
                        {
                            "category": "audio_signal_quality",
                            "severity": "low",
                            "description": w,
                        }
                    )

        # 4) Cross-agent disagreement check
        susp = [r.agent_name for r in agent_results.values() if r.finding_status == FindingSeverity.SUSPICIOUS]
        ok = [r.agent_name for r in agent_results.values() if r.finding_status == FindingSeverity.VERIFIED]
        if susp and ok:
            anomalies.append(
                {
                    "category": "cross_agent_conflict",
                    "severity": "medium",
                    "description": f"Disagreement between {', '.join(susp)} (Suspicious) and {', '.join(ok)} (Verified).",
                }
            )

        # 5) Preprocessing quality flags
        if preprocessing_info:
            for qflag in preprocessing_info.get("quality_warnings", []):
                benign_indicators.append(f"Quality note: {qflag}")

        high_count = sum(1 for a in anomalies if a["severity"] == "high")
        if high_count > 0:
            summary = f"Detected {len(anomalies)} forensic anomaly indicator(s) including {high_count} high-severity integrity flag(s). Anomalies alone do not prove fakery."
            pred_class = "ANOMALY_FLAGGED"
        elif anomalies:
            summary = f"Detected {len(anomalies)} contextual/quality anomaly indicator(s) and {len(benign_indicators)} benign transcoding/metadata note(s). Anomalies are NOT proof of fakery."
            pred_class = "MINOR_ANOMALIES"
        else:
            summary = f"No unusual forensic anomalies detected ({len(benign_indicators)} benign metadata/encoding note(s))."
            pred_class = "NO_ANOMALY"

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=FindingSeverity.INCONCLUSIVE,  # Anomaly alone never sets VERIFIED or SUSPICIOUS verdict
            score=None,
            predicted_class=pred_class,
            summary=summary,
            evidence=anomalies,
            models_used=[{"model": "Deterministic Anomaly Analyzer", "status": "Executed", "detail": f"{len(anomalies)} anomalies, {len(benign_indicators)} benign notes"}],
            details={"anomalies": anomalies, "benign_indicators": benign_indicators},
            limitations=["Anomalies (compression, clipping, screen recording, missing metadata) are NOT proof of manipulation."],
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
