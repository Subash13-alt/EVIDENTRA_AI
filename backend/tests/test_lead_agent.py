"""Unit tests for Lead Investigation Agent deterministic fusion and LangGraph routing."""
from __future__ import annotations

from app.schemas import (
    AgentResultRecord,
    AssessmentClassification,
    ExecutionStatus,
    FindingSeverity,
    MediaModality,
)
from lead_agent.evidence_fusion import fuse_specialist_evidence
from lead_agent.routing import route_agents_for_modality


def test_routing_matches_modalities():
    assert route_agents_for_modality(MediaModality.IMAGE) == ["image", "claim", "metadata", "source"]
    assert route_agents_for_modality(MediaModality.VIDEO) == ["image", "video", "audio", "claim", "metadata", "source"]
    assert route_agents_for_modality(MediaModality.TEXT, disabled_agents=["source"]) == ["claim", "metadata"]


def test_fusion_detects_conflict_and_triggers_stage2():
    results = {
        "image": AgentResultRecord(
            agent_id="image",
            agent_name="Image Forensics",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.SUSPICIOUS,
            score=0.86,
            summary="Suspicious face region",
        ),
        "audio": AgentResultRecord(
            agent_id="audio",
            agent_name="Audio Forensics",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.VERIFIED,
            score=0.14,
            summary="Natural speech",
        ),
    }
    fusion = fuse_specialist_evidence(results)
    assert fusion.conflict_detected is True
    assert fusion.stage2_triggered is True
    assert fusion.classification == AssessmentClassification.INCONCLUSIVE


def test_fusion_never_forces_certainty_when_models_missing():
    results = {
        "image": AgentResultRecord(
            agent_id="image",
            agent_name="Image Forensics",
            execution_status=ExecutionStatus.MODEL_UNAVAILABLE,
            finding_status=FindingSeverity.INCONCLUSIVE,
            score=None,
            summary="Weights missing",
        ),
        "metadata": AgentResultRecord(
            agent_id="metadata",
            agent_name="Metadata & Provenance",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.VERIFIED,
            score=None,
            summary="C2PA present",
        ),
    }
    fusion = fuse_specialist_evidence(results)
    assert fusion.classification == AssessmentClassification.INCONCLUSIVE
    assert len(fusion.missing_evidence) == 1


def test_evd_1fd128e6_replay_likely_authentic_and_counts():
    """Replay EVD-1FD128E6: strong real Image verdict must NOT be overridden to Inconclusive."""
    results = {
        "image": AgentResultRecord(
            agent_id="image",
            agent_name="Image Forensics",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.VERIFIED,
            score=0.0246,
            predicted_class="REAL",
            summary="Imager-1-Pro (97.5% real), Smaug (99.99% real), FF++ (62.2% real).",
        ),
        "claim": AgentResultRecord(
            agent_id="claim",
            agent_name="Claim Verification",
            execution_status=ExecutionStatus.NOT_APPLICABLE,
            finding_status=FindingSeverity.INCONCLUSIVE,
            applicable=False,
            summary="No claim provided or extracted.",
        ),
        "metadata": AgentResultRecord(
            agent_id="metadata",
            agent_name="Metadata & Provenance",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            summary="Missing optional EXIF fields; no suspicious inconsistencies.",
        ),
        "source": AgentResultRecord(
            agent_id="source",
            agent_name="Source Finder",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            summary="NO_MATCH_FOUND in 200-image COVERAGE reference collection.",
        ),
    }
    fusion = fuse_specialist_evidence(results, modality=MediaModality.IMAGE)
    assert fusion.classification == AssessmentClassification.LIKELY_AUTHENTIC
    assert fusion.verdict_badge == "ok"
    assert fusion.conflict_detected is False
    assert fusion.stage2_triggered is False
    assert fusion.agent_counts["scheduled_agents"] == 4
    assert fusion.agent_counts["applicable_agents"] == 3
    assert fusion.agent_counts["not_applicable_agents"] == 1
    assert fusion.agent_counts["failed_agents"] == 0
    assert fusion.agent_counts["inconclusive_agents"] == 2
    assert fusion.agent_counts["verified_or_flagged_agents"] == 1


def test_routing_excludes_source_from_audio_and_document():
    assert "source" not in route_agents_for_modality(MediaModality.AUDIO)
    assert "source" not in route_agents_for_modality(MediaModality.DOCUMENT)
    assert "source" not in route_agents_for_modality(MediaModality.TEXT)


def test_fusion_separates_execution_errors_from_inconclusive():
    results = {
        "audio": AgentResultRecord(
            agent_id="audio",
            agent_name="Audio Forensics",
            execution_status=ExecutionStatus.FAILED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            error="Simulated runtime failure",
            summary="Audio detector failed.",
        ),
        "claim": AgentResultRecord(
            agent_id="claim",
            agent_name="Claim Verification",
            execution_status=ExecutionStatus.NOT_APPLICABLE,
            finding_status=FindingSeverity.INCONCLUSIVE,
            applicable=False,
            summary="No speech claim.",
        ),
        "metadata": AgentResultRecord(
            agent_id="metadata",
            agent_name="Metadata & Provenance",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            summary="Limited container tags.",
        ),
    }
    fusion = fuse_specialist_evidence(results, modality=MediaModality.AUDIO)
    assert fusion.classification == AssessmentClassification.INCONCLUSIVE
    assert fusion.agent_counts["failed_agents"] == 1
    assert fusion.agent_counts["not_applicable_agents"] == 1
    assert fusion.agent_counts["inconclusive_agents"] == 1
    assert len(fusion.error_evidence) == 1


def test_image_cross_domain_conflict_not_cleared_to_authentic():
    """Replay EVD-3A49AB6B (a_fake.jpeg): FF++ Fake=0.6827 vs AI-real MUST NOT return Likely Authentic."""
    results = {
        "image": AgentResultRecord(
            agent_id="image",
            agent_name="Image Forensics",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            score=0.6827,
            predicted_class="DOMAIN_CONFLICT",
            summary="AI-generation low; FF++ face manipulation=Fake (raw Fake=68.27%).",
        ),
        "claim": AgentResultRecord(
            agent_id="claim",
            agent_name="Claim Verification",
            execution_status=ExecutionStatus.NOT_APPLICABLE,
            finding_status=FindingSeverity.INCONCLUSIVE,
            applicable=False,
            summary="No claim available.",
        ),
        "metadata": AgentResultRecord(
            agent_id="metadata",
            agent_name="Metadata & Provenance",
            execution_status=ExecutionStatus.COMPLETED,
            finding_status=FindingSeverity.INCONCLUSIVE,
            summary="No suspicious inconsistencies.",
        ),
    }
    fusion = fuse_specialist_evidence(results, modality=MediaModality.IMAGE)
    assert fusion.classification == AssessmentClassification.INCONCLUSIVE
    assert fusion.verdict_badge == "warn"
    assert fusion.agent_counts["not_applicable_agents"] == 1
    assert fusion.agent_counts["failed_agents"] == 0
