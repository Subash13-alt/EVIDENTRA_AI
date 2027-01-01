"""Focused verification tests for Document Forensics Agent and Lead/Report integration."""
from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from PIL import Image
from reportlab.pdfgen import canvas

from agents.document_agent.ai_text_detector import MODEL_ID, DocumentAITextDetector
from agents.document_agent.document_agent import DocumentForensicsAgent
from app.config import Settings
from app.schemas import ExecutionStatus, MediaModality
from lead_agent.graph import build_investigation_graph
from lead_agent.routing import route_agents_for_modality
from services.database_service import DatabaseService
from services.model_manager import get_model_manager
from services.report_service import ReportService


LONG_SAMPLE_TEXT = (
    "Digital forensics is a branch of forensic science encompassing the recovery, "
    "investigation, examination, and analysis of material found in digital devices and "
    "electronic documents. Investigators carefully preserve original evidence using "
    "cryptographic hashes, inspect internal file structures and embedded metadata, and "
    "document every analytical step in a reproducible chain of custody. Rather than relying "
    "on a single automated indicator, analysts evaluate multiple independent signals before "
    "forming a cautious, evidence-based conclusion suitable for technical review."
)


def _make_clean_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path))
    c.setAuthor("Test Analyst")
    c.setTitle("Clean Forensic Memo")
    c.drawString(72, 720, "EVIDENTRA AI sample authentic PDF document for structural verification.")
    c.showPage()
    c.save()


def _make_long_pdf(path: Path, text: str = LONG_SAMPLE_TEXT) -> None:
    c = canvas.Canvas(str(path))
    c.setAuthor("Test Analyst")
    c.setTitle("Long Forensic Memorandum")
    text_obj = c.beginText(72, 720)
    words = text.split()
    line = ""
    for w in words:
        candidate = f"{line} {w}".strip()
        if len(candidate) > 85:
            text_obj.textLine(line)
            line = w
        else:
            line = candidate
    if line:
        text_obj.textLine(line)
    c.drawText(text_obj)
    c.showPage()
    c.save()


def _make_clean_docx(path: Path) -> None:
    doc = Document()
    doc.core_properties.author = "Test Analyst"
    doc.core_properties.title = "Sample Report"
    doc.core_properties.created = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)
    doc.core_properties.modified = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    doc.add_paragraph("This is a clean sample DOCX document created for verification.")
    doc.save(str(path))


def _make_long_docx(path: Path, text: str = LONG_SAMPLE_TEXT) -> None:
    doc = Document()
    doc.core_properties.author = "Test Analyst"
    doc.core_properties.title = "Long Sample Report"
    doc.core_properties.created = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)
    doc.core_properties.modified = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    doc.add_paragraph(text)
    doc.save(str(path))


def _make_macro_docx(path: Path) -> None:
    base = path.with_name("base_clean.docx")
    _make_clean_docx(base)
    with zipfile.ZipFile(str(base), "r") as zin, zipfile.ZipFile(str(path), "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("word/vbaProject.bin", b"FAKE_VBA_BINARY_MARKER")
    base.unlink(missing_ok=True)


def test_document_agent_registered_in_routing():
    assert route_agents_for_modality(MediaModality.DOCUMENT)[0] == "document"
    assert "document" in route_agents_for_modality(MediaModality.DOCUMENT)


def test_pdf_and_docx_analysis_paths(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "doc.db"))
    agent = DocumentForensicsAgent(cfg)

    # 1) Clean PDF -> LIKELY AUTHENTIC with explanation
    pdf_clean = tmp_path / "clean.pdf"
    _make_clean_pdf(pdf_clean)
    r_pdf = agent.analyze_document(pdf_clean, investigation_id="DOC-1")
    assert r_pdf.execution_status == ExecutionStatus.COMPLETED
    assess_pdf = r_pdf.details["authenticity_assessment"]
    assert assess_pdf["section_title"] == "DOCUMENT AUTHENTICITY ASSESSMENT"
    assert assess_pdf["classification"] == "LIKELY AUTHENTIC"
    assert "Likely Authentic" in assess_pdf["explanation"]

    # 2) Clean DOCX -> LIKELY AUTHENTIC
    docx_clean = tmp_path / "clean.docx"
    _make_clean_docx(docx_clean)
    r_docx = agent.analyze_document(docx_clean, investigation_id="DOC-2")
    assert r_docx.execution_status == ExecutionStatus.COMPLETED
    assert r_docx.details["authenticity_assessment"]["classification"] == "LIKELY AUTHENTIC"
    assert r_docx.details["extracted_text_status"] == "EXTRACTED"

    # 3) DOCX with embedded VBA macro binary -> SUSPICIOUS
    docx_macro = tmp_path / "macro.docx"
    _make_macro_docx(docx_macro)
    r_macro = agent.analyze_document(docx_macro, investigation_id="DOC-3")
    assert r_macro.details["authenticity_assessment"]["classification"] == "SUSPICIOUS"
    assert "vbaProject.bin" in r_macro.details["authenticity_assessment"]["explanation"]

    # 4) Blank/stripped PNG document image -> NEVER falsely flagged SUSPICIOUS
    img_path = tmp_path / "scan.png"
    Image.new("RGB", (300, 300), color=(250, 250, 250)).save(img_path)
    r_img = agent.analyze_document(img_path, investigation_id="DOC-4")
    assert r_img.execution_status == ExecutionStatus.COMPLETED
    assert r_img.details["authenticity_assessment"]["classification"] != "SUSPICIOUS"


def test_ai_text_detector_lazy_status_and_missing_model(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "doc_mm.db"))
    mgr = get_model_manager(cfg)
    statuses = {entry["key"]: entry for entry in mgr.get_status()["models"]}
    assert "document_ai_text" in statuses
    assert statuses["document_ai_text"]["installed"] is True
    assert statuses["document_ai_text"]["loaded"] is False

    # Missing model directory -> honest Detector unavailable (no fake score)
    missing_detector = DocumentAITextDetector(cfg)
    missing_detector.model_dir = tmp_path / "missing_model"
    missing_detector.weights_path = missing_detector.model_dir / "pytorch_model.bin"
    missing_detector.config_path = missing_detector.model_dir / "config.json"
    unavail = missing_detector.analyze_text(LONG_SAMPLE_TEXT, unload_after=True)
    assert unavail.status == "UNAVAILABLE"
    assert unavail.assessment == "Detector unavailable"
    assert unavail.model_available is False
    assert unavail.raw_ai_score is None


def test_ai_text_detector_pdf_docx_and_short_text(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "doc_ai.db"))
    agent = DocumentForensicsAgent(cfg)

    # Short PDF -> INSUFFICIENT_TEXT / Inconclusive, while authenticity remains independent
    short_pdf = tmp_path / "short.pdf"
    _make_clean_pdf(short_pdf)
    r_short = agent.analyze_document(short_pdf, investigation_id="DOC-SHORT")
    ai_short = r_short.details["ai_content_assessment"]
    assert ai_short["status"] == "INSUFFICIENT_TEXT"
    assert ai_short["assessment"] == "Inconclusive"
    assert ai_short["raw_ai_score"] is None
    assert r_short.details["authenticity_assessment"]["classification"] == "LIKELY AUTHENTIC"

    # Long PDF -> real local RoBERTa inference
    long_pdf = tmp_path / "long.pdf"
    _make_long_pdf(long_pdf)
    r_pdf = agent.analyze_document(long_pdf, investigation_id="DOC-LONG-PDF")
    ai_pdf = r_pdf.details["ai_content_assessment"]
    assert ai_pdf["status"] == "COMPLETED"
    assert ai_pdf["model_name"] == MODEL_ID
    assert ai_pdf["assessment"] in {"Likely AI-generated", "Likely Human-written", "Inconclusive"}
    assert 0.0 <= ai_pdf["raw_ai_score"] <= 1.0
    assert ai_pdf["score_calibrated"] is False
    assert ai_pdf["chunks_analyzed"] >= 1
    assert ai_pdf["text_coverage_percent"] > 0.0
    assert "_full_text" not in r_pdf.details["pdf_findings"]
    assert r_pdf.details["authenticity_assessment"]["classification"] == "LIKELY AUTHENTIC"
    assert any(m.get("model") == MODEL_ID for m in r_pdf.models_used)

    # Long DOCX -> real local RoBERTa inference
    long_docx = tmp_path / "long.docx"
    _make_long_docx(long_docx)
    r_docx = agent.analyze_document(long_docx, investigation_id="DOC-LONG-DOCX")
    ai_docx = r_docx.details["ai_content_assessment"]
    assert ai_docx["status"] == "COMPLETED"
    assert ai_docx["model_name"] == MODEL_ID
    assert ai_docx["assessment"] in {"Likely AI-generated", "Likely Human-written", "Inconclusive"}
    assert 0.0 <= ai_docx["raw_ai_score"] <= 1.0
    assert ai_docx["score_calibrated"] is False
    assert ai_docx["chunks_analyzed"] >= 1
    assert ai_docx["text_coverage_percent"] > 0.0
    assert "_full_text" not in r_docx.details["docx_findings"]
    assert r_docx.details["authenticity_assessment"]["classification"] == "LIKELY AUTHENTIC"

    print(
        f"\n[VERIFIED] PDF -> {ai_pdf['assessment']} "
        f"(raw_ai={ai_pdf['raw_ai_score']}, raw_human={ai_pdf['raw_human_score']}, "
        f"label={ai_pdf['predicted_label']}, coverage={ai_pdf['text_coverage_percent']}%, "
        f"chunks={ai_pdf['chunks_analyzed']}/{ai_pdf['total_chunks']}, device={ai_pdf['execution_device']})"
    )
    print(
        f"[VERIFIED] DOCX -> {ai_docx['assessment']} "
        f"(raw_ai={ai_docx['raw_ai_score']}, raw_human={ai_docx['raw_human_score']}, "
        f"label={ai_docx['predicted_label']}, coverage={ai_docx['text_coverage_percent']}%, "
        f"chunks={ai_docx['chunks_analyzed']}/{ai_docx['total_chunks']}, device={ai_docx['execution_device']})"
    )


def test_lead_and_report_include_document_authenticity_assessment(tmp_path: Path):
    cfg = Settings(DATABASE_PATH=str(tmp_path / "doc_e2e.db"), OLLAMA_BASE_URL="http://127.0.0.1:9")
    pdf_path = tmp_path / "memo.pdf"
    _make_long_pdf(pdf_path)

    # Verify Lead LangGraph node executes DocumentForensicsAgent & attaches BOTH sections
    graph = build_investigation_graph(cfg)
    state = graph.invoke(
        {
            "investigation_id": "EVD-DOC-TEST",
            "file_name": pdf_path.name,
            "file_path": str(pdf_path),
            "modality": MediaModality.DOCUMENT.value,
            "claim_text": "",
            "selected_agents": ["document", "metadata"],
            "agent_results": {},
            "trace": [],
            "warnings": [],
        }
    )
    assert "document" in state["agent_results"]
    lead_rep = state["lead_report"]
    assert "document_authenticity_assessment" in lead_rep
    assert "ai_generated_content_assessment" in lead_rep
    assert lead_rep["document_authenticity_assessment"]["explanation"] in lead_rep["summary"]
    assert lead_rep["ai_generated_content_assessment"]["explanation"] in lead_rep["summary"]
    assert lead_rep["ai_generated_content_assessment"]["status"] == "COMPLETED"

    # Persist & verify JSON + PDF report payload contain BOTH separate assessments
    db = DatabaseService(db_path=tmp_path / "doc_e2e.db")
    db.create_investigation(
        investigation_id="EVD-DOC-TEST",
        file_name=pdf_path.name,
        file_path=str(pdf_path),
        file_size=pdf_path.stat().st_size,
        media_type=MediaModality.DOCUMENT,
        sha256_hash="0" * 64,
        claim_text="",
        agents=["document", "metadata"],
    )
    from app.schemas import AgentResultRecord, AssessmentClassification

    for aid, rdict in state["agent_results"].items():
        if aid in {"document", "metadata"}:
            db.save_agent_result("EVD-DOC-TEST", AgentResultRecord.model_validate(rdict))
    db.update_investigation_status(
        "EVD-DOC-TEST",
        status=ExecutionStatus.COMPLETED,
        verdict=lead_rep["verdict_badge"],
        classification=AssessmentClassification(lead_rep["classification"]),
        lead_report=lead_rep,
    )
    detail = db.get_investigation("EVD-DOC-TEST")
    rs = ReportService(cfg)
    payload = rs.build_report_payload(detail)
    assert payload["document_authenticity_assessment"]["section_title"] == "DOCUMENT AUTHENTICITY ASSESSMENT"
    assert payload["ai_generated_content_assessment"]["section_title"] == "AI-GENERATED CONTENT ASSESSMENT"
    assert payload["ai_generated_content_assessment"]["model_name"] == MODEL_ID
    pdf_out = rs.generate_pdf_report(detail)
    assert pdf_out.is_file() and pdf_out.stat().st_size > 1000
    pdf_out.unlink(missing_ok=True)
