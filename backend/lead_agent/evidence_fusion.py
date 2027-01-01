"""Deterministic, modality-aware Python evidence fusion, conflict detection, and classification.

Core principles:
1. Not Applicable agents NEVER count as negative evidence, inconclusive, or failed.
2. Unavailable optional agents NEVER invalidate a valid primary modality detector result.
3. Execution errors are tracked separately from inconclusive findings.
4. Missing metadata is NEVER proof of fakery.
5. A unanimous/verified primary detector verdict (e.g., Image REAL across Imager-1-Pro + Smaug + FF++)
   is NEVER overridden to Inconclusive simply because one uncalibrated raw score slightly exceeds 0.35.
6. No universal 3-agent minimum is required.
7. Genuine contradictions trigger Stage 2 cross-modal recheck and transparent reporting.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set

from app.schemas import (
    AgentResultRecord,
    AssessmentClassification,
    ExecutionStatus,
    FindingSeverity,
    MediaModality,
)
from lead_agent.schemas import EvidenceFusionResult

TOTAL_CORE_SPECIALISTS = 7
CORE_SPECIALIST_IDS: Set[str] = {"image", "video", "audio", "document", "claim", "metadata", "source"}

# Reliability weights applied ONLY when a primary media detector actually returned a raw score
AGENT_SCORE_WEIGHTS: Dict[str, float] = {
    "image": 0.35,
    "video": 0.35,
    "audio": 0.30,
}

# Primary specialist(s) per modality
MODALITY_PRIMARY_AGENTS: Dict[str, Set[str]] = {
    MediaModality.IMAGE.value: {"image"},
    MediaModality.VIDEO.value: {"video", "audio"},
    MediaModality.AUDIO.value: {"audio"},
    MediaModality.DOCUMENT.value: {"document"},
    MediaModality.TEXT.value: {"claim"},
}

# Agents whose 'ok'/'bad' status NEVER solely forces Likely Authentic or Suspicious
CONTEXTUAL_ONLY_AGENTS = {"source", "anomaly", "preprocessing", "integrity_audit", "evidence_verification"}


def _infer_modality(results: Dict[str, AgentResultRecord], modality: Optional[MediaModality]) -> Optional[str]:
    if modality is not None:
        return modality.value if isinstance(modality, MediaModality) else str(modality)
    if "video" in results and results["video"].applicable:
        return MediaModality.VIDEO.value
    if "document" in results and results["document"].applicable:
        return MediaModality.DOCUMENT.value
    if "image" in results and results["image"].applicable:
        return MediaModality.IMAGE.value
    if "audio" in results and results["audio"].applicable:
        return MediaModality.AUDIO.value
    if "claim" in results and results["claim"].applicable:
        return MediaModality.TEXT.value
    return None


def compute_agent_counts(results: Dict[str, AgentResultRecord]) -> Dict[str, int]:
    """Compute honest specialist execution breakdown separating N/A, Unavailable, Error, and Inconclusive."""
    scheduled = [rec for aid, rec in results.items() if aid in CORE_SPECIALIST_IDS]
    not_applicable = 0
    unavailable = 0
    failed = 0
    inconclusive = 0
    completed_success = 0
    applicable = 0

    for rec in scheduled:
        if rec.execution_status == ExecutionStatus.NOT_APPLICABLE or not rec.applicable:
            not_applicable += 1
            continue
        applicable += 1
        if rec.execution_status in {ExecutionStatus.FAILED, ExecutionStatus.NOT_IMPLEMENTED}:
            failed += 1
        elif rec.execution_status in {
            ExecutionStatus.MODEL_UNAVAILABLE,
            ExecutionStatus.DATASET_MISSING,
            ExecutionStatus.INSUFFICIENT_DATA,
        }:
            unavailable += 1
        elif rec.execution_status == ExecutionStatus.COMPLETED:
            if rec.finding_status == FindingSeverity.INCONCLUSIVE:
                inconclusive += 1
            else:
                completed_success += 1
        else:
            inconclusive += 1

    return {
        "total_specialist_agents": TOTAL_CORE_SPECIALISTS,
        "scheduled_agents": len(scheduled),
        "applicable_agents": applicable,
        "completed_agents": completed_success + inconclusive,
        "verified_or_flagged_agents": completed_success,
        "inconclusive_agents": inconclusive,
        "not_applicable_agents": not_applicable,
        "unavailable_agents": unavailable,
        "failed_agents": failed,
    }


def fuse_specialist_evidence(
    results: Dict[str, AgentResultRecord],
    modality: Optional[MediaModality] = None,
) -> EvidenceFusionResult:
    """Fuse specialist findings deterministically using modality-aware policies."""
    mod_key = _infer_modality(results, modality)
    primary_set = MODALITY_PRIMARY_AGENTS.get(mod_key or "", set())
    agent_counts = compute_agent_counts(results)

    suspicious_agents: List[str] = []
    verified_agents: List[str] = []
    inconclusive_agents: List[str] = []
    not_applicable_names: List[str] = []
    missing_evidence: List[str] = []
    execution_errors: List[str] = []
    verified_findings: List[str] = []
    model_interpretations: List[str] = []
    disagreements: List[str] = []
    reasoning_steps: List[str] = []
    primary_evaluated: List[str] = []

    weighted_sum = 0.0
    weight_total = 0.0
    scored_values: List[float] = []

    # Primary detectors that explicitly verified or flagged for this modality
    primary_verified: List[str] = []
    primary_suspicious: List[str] = []
    primary_missing: List[str] = []

    for agent_id, rec in results.items():
        # For VIDEO investigations, 'image' mirrors video frame analysis — do not double-count it
        if mod_key == MediaModality.VIDEO.value and agent_id == "image":
            continue

        if agent_id in CORE_SPECIALIST_IDS and (rec.execution_status == ExecutionStatus.NOT_APPLICABLE or not rec.applicable):
            not_applicable_names.append(rec.agent_name)
            continue

        if agent_id == "source":
            if rec.applicable and rec.execution_status == ExecutionStatus.COMPLETED:
                verified_findings.append(f"[{rec.agent_name}] {rec.summary}")
            elif rec.execution_status in {ExecutionStatus.DATASET_MISSING, ExecutionStatus.MODEL_UNAVAILABLE, ExecutionStatus.FAILED}:
                missing_evidence.append(f"{rec.agent_name} ({rec.execution_status.value}): {rec.error or rec.summary}")
            continue

        if agent_id in CONTEXTUAL_ONLY_AGENTS:
            continue

        if rec.execution_status == ExecutionStatus.NOT_APPLICABLE or not rec.applicable:
            continue

        is_primary = agent_id in primary_set
        if is_primary:
            primary_evaluated.append(rec.agent_name)

        if rec.execution_status in {ExecutionStatus.FAILED, ExecutionStatus.NOT_IMPLEMENTED}:
            msg = f"{rec.agent_name}: {rec.error or rec.summary}"
            execution_errors.append(msg)
            if is_primary:
                primary_missing.append(rec.agent_name)
            continue

        if rec.execution_status in {
            ExecutionStatus.MODEL_UNAVAILABLE,
            ExecutionStatus.DATASET_MISSING,
            ExecutionStatus.INSUFFICIENT_DATA,
        }:
            missing_evidence.append(
                f"{rec.agent_name} ({rec.execution_status.value}): {rec.error or rec.summary}"
            )
            if is_primary:
                primary_missing.append(rec.agent_name)
            continue

        # Rule: missing/unavailable metadata or valid C2PA alone never proves authenticity or fakery
        if agent_id == "metadata" and rec.finding_status == FindingSeverity.INCONCLUSIVE:
            inconclusive_agents.append(rec.agent_name)
            verified_findings.append(f"[{rec.agent_name}] {rec.summary}")
            continue
        if agent_id == "metadata" and rec.finding_status == FindingSeverity.VERIFIED:
            verified_findings.append(f"[{rec.agent_name}] {rec.summary}")
            continue

        if rec.finding_status == FindingSeverity.SUSPICIOUS:
            suspicious_agents.append(rec.agent_name)
            if is_primary:
                primary_suspicious.append(rec.agent_name)
        elif rec.finding_status == FindingSeverity.VERIFIED:
            verified_agents.append(rec.agent_name)
            if is_primary:
                primary_verified.append(rec.agent_name)
        else:
            inconclusive_agents.append(rec.agent_name)

        if agent_id in {"metadata", "source", "claim", "document"}:
            verified_findings.append(f"[{rec.agent_name}] {rec.summary}")
        else:
            model_interpretations.append(f"[{rec.agent_name}] {rec.summary}")

        if agent_id in AGENT_SCORE_WEIGHTS and rec.score is not None:
            w = AGENT_SCORE_WEIGHTS[agent_id]
            weighted_sum += w * rec.score
            weight_total += w
            scored_values.append(rec.score)

    fused_score: Optional[float] = round(weighted_sum / weight_total, 4) if weight_total > 0 else None

    # Genuine conflicts only (avoid false conflict when e.g. metadata is just INCONCLUSIVE/MISSING)
    direct_conflict = bool(suspicious_agents and verified_agents)
    spread_conflict = len(scored_values) >= 2 and (max(scored_values) - min(scored_values)) > 0.35
    # Borderline applies only when no clear verified/suspicious primary specialist decision exists
    borderline = (
        fused_score is not None
        and 0.35 <= fused_score <= 0.65
        and not primary_verified
        and not primary_suspicious
    )

    conflict_detected = direct_conflict or spread_conflict
    stage2_triggered = conflict_detected or borderline

    if direct_conflict:
        disagreements.append(
            f"Specialist disagreement: {', '.join(suspicious_agents)} flagged suspicious signals "
            f"while {', '.join(verified_agents)} reported authentic/verified signals."
        )
    if spread_conflict:
        disagreements.append(
            f"Detector raw score spread delta={max(scored_values) - min(scored_values):.2f} > 0.35 across modalities."
        )

    # Strong deterministic flags
    has_c2pa_invalid = (
        "metadata" in results
        and (results["metadata"].details or {}).get("c2pa_status") == "INVALID"
    )
    has_metadata_suspicious = (
        "metadata" in results
        and results["metadata"].applicable
        and results["metadata"].finding_status == FindingSeverity.SUSPICIOUS
        and bool(
            (results["metadata"].details or {}).get("c2pa_status") == "INVALID"
            or (results["metadata"].details or {}).get("suspicious_inconsistencies")
        )
    )
    has_document_suspicious = (
        "document" in results
        and results["document"].applicable
        and results["document"].finding_status == FindingSeverity.SUSPICIOUS
    )
    has_claim_refuted = (
        "claim" in results
        and results["claim"].applicable
        and results["claim"].finding_status == FindingSeverity.SUSPICIOUS
        and results["claim"].predicted_class == "REFUTES"
    )
    has_strong_single_media = any(
        aid in results
        and results[aid].applicable
        and results[aid].finding_status == FindingSeverity.SUSPICIOUS
        and (results[aid].score or 0.0) >= 0.72
        for aid in ("image", "video", "audio")
    )

    # ------------------------------------------------------------------
    # Modality-aware final decision (no forced 3-agent minimum, no N/A penalty)
    # ------------------------------------------------------------------
    if (
        len(suspicious_agents) >= 2
        or has_c2pa_invalid
        or has_metadata_suspicious
        or (has_strong_single_media and not direct_conflict)
        or (primary_suspicious and not verified_agents)
        or (has_document_suspicious and not primary_verified and not direct_conflict)
        or (has_claim_refuted and not suspicious_agents and not verified_agents)
    ):
        classification = AssessmentClassification.SUSPICIOUS
        verdict_badge = "bad"
        reasons_susp: List[str] = []
        if has_c2pa_invalid:
            reasons_susp.append("invalid C2PA cryptographic signature")
        elif has_metadata_suspicious:
            reasons_susp.append("concrete metadata inconsistency")
        if len(suspicious_agents) >= 2:
            reasons_susp.append(f"multiple suspicious specialists ({', '.join(suspicious_agents)})")
        elif primary_suspicious and not primary_verified:
            reasons_susp.append(f"primary modality detector flagged suspicious signals ({', '.join(primary_suspicious)})")
        if has_strong_single_media and not primary_verified and not any("primary modality" in r for r in reasons_susp):
            reasons_susp.append("strong uncalibrated media-detector signal")
        if has_document_suspicious and not primary_verified:
            reasons_susp.append("suspicious document structural/tampering indicators")
        if has_claim_refuted and not verified_agents:
            reasons_susp.append("claim refuted by verified local knowledge-base citations")
        final_rationale = f"Final classification is 'Suspicious' due to: {'; '.join(reasons_susp) or 'suspicious specialist evidence'}."

    elif (
        (primary_verified and not suspicious_agents and not spread_conflict)
        or (verified_agents and not suspicious_agents and not primary_missing and not spread_conflict)
    ):
        classification = AssessmentClassification.LIKELY_AUTHENTIC
        verdict_badge = "ok"
        drivers = primary_verified if primary_verified else verified_agents
        final_rationale = (
            f"Final classification is 'Likely Authentic' because {', '.join(drivers)} returned verified/authentic findings "
            "with no suspicious indicators or cross-specialist contradictions."
        )
        if not_applicable_names:
            final_rationale += f" Not Applicable agents ({', '.join(not_applicable_names)}) were excluded and did not count as negative evidence."

    else:
        classification = AssessmentClassification.INCONCLUSIVE
        verdict_badge = "warn"
        inc_reasons: List[str] = []
        if conflict_detected:
            inc_reasons.append("conflicting signals across specialists")
        if primary_missing:
            inc_reasons.append(f"primary modality check(s) unavailable/failed ({', '.join(primary_missing)})")
        if not verified_agents and not suspicious_agents:
            inc_reasons.append("applicable checks returned insufficient or inconclusive evidence")
        if borderline:
            inc_reasons.append(f"borderline weighted raw detector signal ({fused_score:.4f})")
        final_rationale = (
            f"Final classification is 'Inconclusive' because: "
            f"{'; '.join(inc_reasons) or 'evidence was insufficient to establish authenticity or tampering'}."
        )

    reasoning_steps.append(final_rationale)
    reasoning_steps.append(
        f"Modality policy ({mod_key or 'general'}): "
        f"{agent_counts['applicable_agents']} applicable / {agent_counts['completed_agents']} completed "
        f"({len(suspicious_agents)} suspicious, {len(verified_agents)} verified, "
        f"{len(inconclusive_agents)} inconclusive), "
        f"{agent_counts['not_applicable_agents']} Not Applicable (excluded), "
        f"{agent_counts['unavailable_agents']} unavailable, {agent_counts['failed_agents']} error."
    )
    if execution_errors:
        reasoning_steps.append(
            f"Execution errors occurred (distinct from inconclusive evidence): {'; '.join(execution_errors)}."
        )
    if fused_score is not None:
        reasoning_steps.append(
            f"Weighted raw detector signal (uncalibrated, NOT a probability of truth): {fused_score:.4f}."
        )
    else:
        reasoning_steps.append("No probabilistic detector scores were available; decision relies on deterministic verification.")
    if missing_evidence and not execution_errors:
        reasoning_steps.append(
            "Unavailable optional/supporting checks are reported transparently and did not override completed primary findings."
        )
    if stage2_triggered:
        reasoning_steps.append("Stage 2 cross-modal check triggered due to genuine disagreement or borderline primary score.")

    return EvidenceFusionResult(
        classification=classification,
        verdict_badge=verdict_badge,
        fused_score=fused_score,
        score_calibrated=False,
        modality=mod_key,
        primary_agents_evaluated=primary_evaluated,
        agent_counts=agent_counts,
        conflict_detected=conflict_detected,
        stage2_triggered=stage2_triggered,
        disagreements=disagreements,
        missing_evidence=missing_evidence,
        error_evidence=execution_errors,
        not_applicable_agents=not_applicable_names,
        verified_findings=verified_findings,
        model_interpretations=model_interpretations,
        reasoning_steps=reasoning_steps,
    )
