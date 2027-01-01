"""Essential verification tests for Claim Verification, Metadata & Provenance, and Source Finder agents."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from reportlab.pdfgen import canvas

from agents.claim_rag_agent.claim_agent import ClaimVerificationAgent
from agents.claim_rag_agent.content_extractor import extract_claim_text_from_media
from agents.metadata_agent.metadata_agent import MetadataAnalysisAgent
from agents.source_finder_agent.source_finder_agent import SourceFinderAgent
from app.config import Settings
from app.schemas import (
    AgentResultRecord,
    AssessmentClassification,
    ExecutionStatus,
    FindingSeverity,
    MediaModality,
)
from lead_agent.graph import build_investigation_graph
from services.database_service import DatabaseService
from services.report_service import ReportService


def _make_factual_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path))
    c.setAuthor("Forensic Tester")
    c.setTitle("Fact Verification Memo")
    c.drawString(
        72,
        720,
        "Vitamin D supplementation reduces the risk of acute respiratory tract infections in clinical studies.",
    )
    c.showPage()
    c.save()


def test_claim_verification_extraction_manual_and_not_applicable(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "claim.db"), OLLAMA_BASE_URL="http://127.0.0.1:9")
    agent = ClaimVerificationAgent(cfg)

    # 1) Blank image with no manual claim -> NOT_APPLICABLE (honest OCR unavailable note if Tesseract missing)
    img_path = tmp_path / "blank.png"
    Image.new("RGB", (128, 128), color=(240, 240, 240)).save(img_path)
    ext_img = extract_claim_text_from_media(img_path, MediaModality.IMAGE)
    r_na = agent.verify_claim(
        claim_text="",
        investigation_id="CLM-NA",
        extracted_text=ext_img["text"],
        content_source=ext_img["source"],
        extraction_notes=ext_img["notes"],
        unavailable_checks=ext_img["unavailable_checks"],
    )
    assert r_na.execution_status == ExecutionStatus.NOT_APPLICABLE
    assert r_na.predicted_class == "NOT_APPLICABLE"
    assert "Not Applicable" in r_na.details["explanation"]

    # 2) PDF with factual sentence -> extracted text queried against local 622-doc KB
    pdf_path = tmp_path / "claim.pdf"
    _make_factual_pdf(pdf_path)
    ext_pdf = extract_claim_text_from_media(pdf_path, MediaModality.DOCUMENT)
    assert "Vitamin D" in ext_pdf["text"]
    r_pdf = agent.verify_claim(
        claim_text="",
        investigation_id="CLM-PDF",
        extracted_text=ext_pdf["text"],
        content_source=ext_pdf["source"],
        extraction_notes=ext_pdf["notes"],
        unavailable_checks=ext_pdf["unavailable_checks"],
    )
    assert r_pdf.execution_status == ExecutionStatus.COMPLETED
    assert r_pdf.details["claim_source"] == "document_pdf_text"
    assert r_pdf.details["indexed_document_count"] > 0
    assert len(r_pdf.details["retrieved_evidence"]) > 0
    assert r_pdf.details["explanation"]

    # 3) Manual claim takes priority
    r_man = agent.verify_claim(
        claim_text="Aspirin reduces fever in adults.",
        investigation_id="CLM-MAN",
        extracted_text=ext_pdf["text"],
        content_source=ext_pdf["source"],
    )
    assert r_man.details["claim_source"] == "manual"
    print(f"\n[VERIFIED] Claim PDF -> source={r_pdf.details['claim_source']}, kb_docs={r_pdf.details['indexed_document_count']}, hits={len(r_pdf.details['retrieved_evidence'])}, outcome={r_pdf.predicted_class}")


def test_metadata_missing_vs_suspicious_and_pdf_fallback(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "meta.db"))
    agent = MetadataAnalysisAgent(cfg)

    # 1) Clean PNG with stripped metadata -> INCONCLUSIVE (NEVER SUSPICIOUS)
    clean_png = tmp_path / "stripped.png"
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(clean_png)
    r_clean = agent.analyze_file(clean_png, investigation_id="META-CLEAN")
    assert r_clean.execution_status == ExecutionStatus.COMPLETED
    assert r_clean.finding_status == FindingSeverity.INCONCLUSIVE
    assert r_clean.details["magic_signature_valid"] is True
    assert r_clean.details["suspicious_inconsistencies"] == []
    assert len(r_clean.details["missing_fields"]) > 0
    assert "NOT proof of forgery" in r_clean.details["explanation"]

    # 2) Spoofed extension (.png containing plain text) -> SUSPICIOUS due to real magic-byte mismatch
    spoof_png = tmp_path / "spoofed.png"
    spoof_png.write_bytes(b"THIS IS NOT A REAL PNG FILE HEADER")
    r_spoof = agent.analyze_file(spoof_png, investigation_id="META-SPOOF")
    assert r_spoof.finding_status == FindingSeverity.SUSPICIOUS
    assert r_spoof.details["magic_signature_valid"] is False
    assert len(r_spoof.details["suspicious_inconsistencies"]) >= 1

    # 3) PDF metadata extracted via Python fallback even without ExifTool
    pdf_path = tmp_path / "meta.pdf"
    _make_factual_pdf(pdf_path)
    r_pdf = agent.analyze_file(pdf_path, investigation_id="META-PDF")
    assert r_pdf.execution_status == ExecutionStatus.COMPLETED
    assert r_pdf.finding_status != FindingSeverity.SUSPICIOUS
    assert r_pdf.details["exif_fields"].get("Author") == "Forensic Tester"
    assert r_pdf.details["exif_fields"].get("PageCount") == 1
    print(f"\n[VERIFIED] Metadata clean={r_clean.finding_status.value}, spoof={r_spoof.finding_status.value}, pdf_source={r_pdf.details['exif_source']}, pdf_tags={len(r_pdf.details['exif_fields'])}")


def test_source_finder_coverage_match_and_no_match(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "src.db"))
    agent = SourceFinderAgent(cfg)

    coverage_1t = cfg.datasets_dir / "source_images" / "Coverage" / "image" / "1t.tif"
    assert coverage_1t.is_file(), "Expected COVERAGE dataset image 1t.tif"

    # 1) Query with actual COVERAGE tampered variant image -> real pHash + OpenCLIP + OpenCV ORB matches
    r_match = agent.find_sources(coverage_1t, MediaModality.IMAGE, investigation_id="SRC-MATCH")
    assert r_match.execution_status == ExecutionStatus.COMPLETED
    assert r_match.details["reference_count"] == 200
    assert "COVERAGE" in r_match.details["collections"]
    assert len(r_match.details["matches"]) >= 1
    assert r_match.details["matches"][0]["collection"] == "COVERAGE"
    assert len(r_match.details["opencv_matches"]) >= 1
    assert r_match.details["opencv_matches"][0]["good_matches"] > 0

    # 2) Query with unrelated solid color PNG -> honest NO_MATCH_FOUND explanation
    noise_png = tmp_path / "unrelated.png"
    Image.new("RGB", (256, 256), color=(12, 34, 56)).save(noise_png)
    r_nomatch = agent.find_sources(noise_png, MediaModality.IMAGE, investigation_id="SRC-NONE")
    assert r_nomatch.execution_status == ExecutionStatus.COMPLETED
    assert r_nomatch.predicted_class == "NO_MATCH_FOUND"
    assert "does NOT prove" in r_nomatch.details["explanation"]
    print(
        f"\n[VERIFIED] Source COVERAGE match={r_match.predicted_class} "
        f"(refs={r_match.details['reference_count']}, phash_top={r_match.details['matches'][0]['filename']}, "
        f"clip_hits={len(r_match.details['clip_matches'])}, orb_top_good={r_match.details['opencv_matches'][0]['good_matches']})"
    )


def test_lead_and_reports_integrate_all_three_agents(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "lead_cms.db"), OLLAMA_BASE_URL="http://127.0.0.1:9")
    pdf_path = tmp_path / "full_memo.pdf"
    _make_factual_pdf(pdf_path)

    graph = build_investigation_graph(cfg)
    state = graph.invoke(
        {
            "investigation_id": "EVD-CMS-01",
            "file_name": pdf_path.name,
            "file_path": str(pdf_path),
            "modality": MediaModality.DOCUMENT.value,
            "claim_text": "",
            "selected_agents": ["claim", "metadata", "source"],
            "agent_results": {},
            "trace": [],
            "warnings": [],
        }
    )

    lead_rep = state["lead_report"]
    assert "provenance_and_claim_assessments" in lead_rep
    for aid in ("claim", "metadata", "source"):
        assert aid in lead_rep["provenance_and_claim_assessments"]
        assert lead_rep["provenance_and_claim_assessments"][aid]["explanation"]

    # Claim should have auto-extracted from the PDF even though manual claim_text was empty
    assert state["agent_results"]["claim"]["details"]["claim_source"] == "document_pdf_text"
    # Evidence verification should report no integrity issues
    ev_res = state["agent_results"]["evidence_verification"]
    assert ev_res["details"]["issues"] == []
    # Fusion rationale explains the final classification
    assert any("Final classification is" in step for step in lead_rep["fusion"]["reasoning_steps"])

    # Verify JSON + PDF report payloads
    db = DatabaseService(db_path=tmp_path / "lead_cms.db")
    db.create_investigation(
        investigation_id="EVD-CMS-01",
        file_name=pdf_path.name,
        file_path=str(pdf_path),
        file_size=pdf_path.stat().st_size,
        media_type=MediaModality.DOCUMENT,
        sha256_hash="0" * 64,
        claim_text="",
        agents=["claim", "metadata", "source"],
    )
    for aid in ("claim", "metadata", "source"):
        db.save_agent_result("EVD-CMS-01", AgentResultRecord.model_validate(state["agent_results"][aid]))
    db.update_investigation_status(
        "EVD-CMS-01",
        status=ExecutionStatus.COMPLETED,
        verdict=lead_rep["verdict_badge"],
        classification=AssessmentClassification(lead_rep["classification"]),
        lead_report=lead_rep,
    )
    detail = db.get_investigation("EVD-CMS-01")
    rs = ReportService(cfg)
    payload = rs.build_report_payload(detail)
    assert payload["evidence_and_source_references"]["claim_source"] == "document_pdf_text"
    assert "metadata_missing_fields" in payload["evidence_and_source_references"]
    assert "provenance_and_claim_assessments" in payload
    pdf_out = rs.generate_pdf_report(detail)
    assert pdf_out.is_file() and pdf_out.stat().st_size > 1000
    pdf_out.unlink(missing_ok=True)
    print(f"\n[VERIFIED] Lead report classification={lead_rep['classification']}, rationale={lead_rep['fusion']['reasoning_steps'][0]}")
