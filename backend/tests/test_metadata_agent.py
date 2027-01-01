"""Unit and real-sample tests for Metadata Analysis Agent & C2PA Content Credentials verification."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from agents.metadata_agent.c2pa_checker import inspect_c2pa_credentials
from agents.metadata_agent.metadata_agent import MetadataAnalysisAgent
from app.config import Settings
from app.schemas import AssessmentClassification, ExecutionStatus, FindingSeverity, MediaModality
from lead_agent.evidence_fusion import fuse_specialist_evidence

C2PA_LEGACY_DIR = (
    Path(__file__).resolve().parent.parent
    / "datasets"
    / "metadata"
    / "public-testfiles-main"
    / "legacy"
    / "1.4"
    / "image"
    / "jpeg"
)


def test_metadata_agent_missing_exif_not_flagged_as_fake(tmp_path: Path):
    img_path = tmp_path / "stripped.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_path)

    agent = MetadataAnalysisAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    res = agent.analyze_file(img_path, investigation_id="TEST-META")
    assert res.execution_status == ExecutionStatus.COMPLETED
    # Missing metadata & missing C2PA must NEVER produce 'bad' (Suspicious)
    assert res.finding_status != FindingSeverity.SUSPICIOUS
    assert res.details["c2pa_status"] == "MISSING"
    assert res.details["c2pa_details"]["manifest_present"] is False
    assert len(res.details["sha256_hash"]) == 64


def test_c2pa_positive_untrusted_cert_verified_with_provenance():
    sample = C2PA_LEGACY_DIR / "adobe-20220124-CA.jpg"
    status, details = inspect_c2pa_credentials(sample)
    assert status == "VERIFIED"
    assert details["manifest_present"] is True
    assert details["signature_valid"] is True
    assert details["certificate_trust"] == "UNTRUSTED_OR_SELF_SIGNED"
    assert details["claim_generator"]
    assert details["signature_info"]["issuer"]
    assert len(details["actions"]) >= 1
    assert len(details["ingredients"]) >= 1
    print(f"[VERIFIED] C2PA positive {sample.name}: status={status}, trust={details['certificate_trust']}, actions={len(details['actions'])}")


def test_c2pa_invalid_signature_and_data_hash_detected():
    for fname, expected_code in [
        ("adobe-20220124-E-sig-CA.jpg", "claimSignature.mismatch"),
        ("adobe-20220124-E-dat-CA.jpg", "assertion.dataHash.mismatch"),
    ]:
        sample = C2PA_LEGACY_DIR / fname
        status, details = inspect_c2pa_credentials(sample)
        assert status == "INVALID"
        assert details["manifest_present"] is True
        assert details["signature_valid"] is False
        codes = [str(e.get("code")) for e in details.get("validation_errors") or []]
        assert expected_code in codes
        print(f"[VERIFIED] C2PA invalid {fname}: status={status}, codes={codes}")


def test_c2pa_missing_and_unavailable_never_vote_suspicious_or_authentic(tmp_path: Path):
    # Unsupported format (.txt) -> UNAVAILABLE
    txt = tmp_path / "notes.txt"
    txt.write_text("plain text without C2PA support", encoding="utf-8")
    st_unavail, det_unavail = inspect_c2pa_credentials(txt)
    assert st_unavail in {"UNAVAILABLE", "MISSING"}
    assert "reason" in det_unavail

    # Valid C2PA alone must NOT promote overall investigation to Likely Authentic when primary detector is inconclusive
    agent = MetadataAnalysisAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    meta_rec = agent.analyze_file(C2PA_LEGACY_DIR / "adobe-20220124-CA.jpg", investigation_id="C2PA-FUSION")
    assert meta_rec.details["c2pa_status"] == "VERIFIED"
    fusion = fuse_specialist_evidence({"metadata": meta_rec}, modality=MediaModality.IMAGE)
    assert fusion.classification == AssessmentClassification.INCONCLUSIVE
    assert fusion.verdict_badge == "warn"
