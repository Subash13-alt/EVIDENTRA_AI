"""Unit tests for Supporting Agents (8–14) and Central Lazy ModelManager."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from agents.supporting.anomaly_agent import AnomalyDetectionAgent
from agents.supporting.dataset_validation_agent import DatasetValidationAgent
from agents.supporting.evidence_verification_agent import EvidenceVerificationAgent
from agents.supporting.integrity_audit_agent import IntegrityAuditAgent, verify_audit_chain
from agents.supporting.model_calibration_agent import compute_binary_metrics
from agents.supporting.preprocessing_agent import MediaPreprocessingAgent
from app.config import get_settings
from app.schemas import AgentResultRecord, AuditEvent, ExecutionStatus, FindingSeverity, MediaModality, StandardExecutionStatus
from services.model_manager import get_model_manager


def test_model_manager_lazy_status():
    mgr = get_model_manager(get_settings())
    status = mgr.get_status()
    assert status["strategy"] == "lazy_sequential_loading"
    assert len(status["models"]) >= 7
    assert "ollama" in status and "memory" in status
    # Installed and loaded must be separate fields
    for m in status["models"]:
        assert "installed" in m and "loaded" in m and "execution_device" in m


def test_standard_agent_output_schema_sync():
    rec = AgentResultRecord(
        investigation_id="EVD-TEST",
        agent_id="image",
        agent_name="Image Forensics",
        execution_status=ExecutionStatus.FAILED,
        error="simulated failure",
    )
    assert rec.standard_status == StandardExecutionStatus.ERROR
    assert rec.error_message == "simulated failure"
    assert rec.calibrated_confidence is None


def test_supporting_preprocessing_and_integrity(tmp_path: Path):
    img = tmp_path / "valid.png"
    Image.new("RGB", (240, 240), color=(40, 90, 140)).save(img)

    prep = MediaPreprocessingAgent().inspect("EVD-1", img, MediaModality.IMAGE)
    assert prep.execution_status == ExecutionStatus.COMPLETED
    assert prep.details["width"] == 240

    ia = IntegrityAuditAgent()
    snap = ia.record_snapshot("EVD-1", img)
    assert snap.details["file_preserved"] is True
    assert len(snap.details["sha256_recomputed"]) == 64

    # Audit chain verification
    import hashlib

    prev = "0" * 64
    t = "2026-12-29T00:00:00+00:00"
    h1 = hashlib.sha256(f"{prev}created{t}".encode()).hexdigest()
    ev = AuditEvent(action="created", time=t, prev=prev, hash=h1)
    assert verify_audit_chain([ev])["valid"] is True
    ev_bad = AuditEvent(action="tampered", time=t, prev=prev, hash=h1)
    assert verify_audit_chain([ev_bad])["valid"] is False


def test_supporting_evidence_verification_catches_fabricated_citation():
    claim_rec = AgentResultRecord(
        investigation_id="EVD-2",
        agent_id="claim",
        agent_name="Claim Verification",
        execution_status=ExecutionStatus.COMPLETED,
        finding_status=FindingSeverity.VERIFIED,
        details={
            "retrieved_evidence": [{"doc_id": "REAL-1"}],
            "claim_results": [{"claim": "x", "outcome": "SUPPORTS", "citations": ["FAKE-999"]}],
        },
    )
    ver = EvidenceVerificationAgent().verify("EVD-2", {"claim": claim_rec})
    assert ver.finding_status == FindingSeverity.INCONCLUSIVE
    assert any("FAKE-999" in i for i in ver.details["issues"])


def test_supporting_anomaly_does_not_mark_missing_metadata_fake():
    meta_rec = AgentResultRecord(
        investigation_id="EVD-3",
        agent_id="metadata",
        agent_name="Metadata & Provenance",
        execution_status=ExecutionStatus.COMPLETED,
        finding_status=FindingSeverity.INCONCLUSIVE,
        details={"c2pa_status": "MISSING", "metadata_anomalies": []},
    )
    anom = AnomalyDetectionAgent().analyze("EVD-3", {"metadata": meta_rec})
    assert anom.finding_status == FindingSeverity.INCONCLUSIVE
    assert anom.predicted_class == "NO_ANOMALY"


def test_calibration_metrics_calculation():
    m = compute_binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["f1_score"] == 1.0
    assert m["fpr"] == 0.0
    assert m["fnr"] == 0.0


def test_dataset_validation_read_only():
    rep = DatasetValidationAgent(get_settings()).run_validation(save_manifest=False)
    names = {d["name"] for d in rep["datasets"]}
    assert any("COVERAGE" in n for n in names)
    assert any("C2PA" in n for n in names)
