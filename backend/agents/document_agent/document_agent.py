"""Dedicated Document Forensics Agent coordinator.

Supports:
  - PDF documents (including scanned PDFs)
  - DOCX documents (OOXML XML structure, properties, macros, tracked changes)
  - PNG / JPG / JPEG / WEBP document images (OCR + ELA/noise visual forensics + metadata/C2PA)

Follows the standard AgentResultRecord contract and produces a mandatory
`DOCUMENT AUTHENTICITY ASSESSMENT` section with a grounded natural-language explanation.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from agents.document_agent.ai_text_detector import DocumentAITextDetector
from agents.document_agent.docx_analyzer import analyze_docx_file
from agents.document_agent.explanation_builder import build_authenticity_assessment
from agents.document_agent.image_forensics import analyze_document_images
from agents.document_agent.ocr_analyzer import run_ocr_on_images
from agents.document_agent.pdf_analyzer import analyze_pdf_file
from agents.document_agent.schemas import DocumentAnalysisResult
from agents.metadata_agent.c2pa_checker import inspect_c2pa_credentials
from agents.metadata_agent.exif_extractor import extract_pillow_exif
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso

SUPPORTED_DOCUMENT_EXTS = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class DocumentForensicsAgent:
    """Specialist Agent: Deterministic forensic analysis of PDF, DOCX, scanned PDFs, and document images."""

    agent_id = "document"
    agent_name = "Document Forensics"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.ai_text_detector = DocumentAITextDetector(self.settings)

    def analyze_document(
        self,
        file_path: Optional[Path],
        investigation_id: str = "standalone",
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "Missing metadata, absent creation dates, OCR unavailability/failures, unusual formatting, or common editors (Word, LibreOffice, Google Docs) are NEVER treated as proof of forgery.",
            "Document visual forensics (ELA / noise residuals) highlight possible anomalies only and cannot independently prove text replacement.",
            "Full PKI certificate-chain validation for PDF/OOXML digital signatures requires an external trusted CA store (e.g. pyHanko).",
            "Results are investigative assessments, not legally certified document authentication.",
        ]

        if file_path is None or not file_path.is_file():
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NOT_APPLICABLE",
                summary="No document file provided for Document Forensics analysis.",
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_DOCUMENT_EXTS:
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="UNSUPPORTED_FORMAT",
                summary=f"Format '{ext}' is not supported by the Document Forensics Agent.",
                limitations=limitations,
                warnings=[f"Unsupported document extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_DOCUMENT_EXTS))}."],
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        file_size = file_path.stat().st_size
        sha256_hex = _sha256_file(file_path)
        warnings: List[str] = []
        checks_passed: List[str] = ["SHA-256 integrity hash computed."]
        checks_failed_or_unavailable: List[str] = []
        models_used: List[Dict[str, Any]] = [{"model": "SHA-256 File Integrity", "status": "Executed", "detail": sha256_hex[:16] + "..."}]
        suspicious_indicators: List[Dict[str, Any]] = []
        benign_observations: List[str] = []

        pdf_findings: Optional[Dict[str, Any]] = None
        docx_findings: Optional[Dict[str, Any]] = None
        ocr_findings: Optional[Dict[str, Any]] = None
        image_forensics: Optional[Dict[str, Any]] = None
        metadata_findings: Dict[str, Any] = {}
        embedded_images: List[Image.Image] = []
        page_count: Optional[int] = None
        text_status = "EMPTY"
        char_count = 0
        word_count = 0
        text_excerpt = ""
        full_text_for_ai = ""
        signature_status = "MISSING"
        doc_fmt = ext.lstrip(".")

        # 1) C2PA Content Credentials check (reusing existing deterministic module read-only)
        c2pa_status, c2pa_details = inspect_c2pa_credentials(file_path)
        models_used.append({"model": "c2pa-python Inspector", "status": "Executed", "detail": f"C2PA={c2pa_status}"})
        if c2pa_status == "VERIFIED":
            trust = c2pa_details.get("certificate_trust")
            if trust == "UNTRUSTED_OR_SELF_SIGNED":
                checks_passed.append("Embedded C2PA manifest intact (signing certificate untrusted/self-signed).")
            else:
                checks_passed.append("Embedded C2PA Content Credentials validated cleanly.")
            if c2pa_details.get("ai_generative_assertion"):
                benign_observations.append(
                    f"C2PA manifest asserts AI/algorithmic origin ({', '.join(c2pa_details.get('ai_source_types') or [])})."
                )
        elif c2pa_status == "INVALID":
            suspicious_indicators.append(
                {
                    "type": "c2pa_invalid_signature",
                    "severity": "high",
                    "description": c2pa_details.get("reason")
                    or "Embedded C2PA credential failed cryptographic validation (possible post-signing alteration).",
                }
            )
            checks_failed_or_unavailable.append("C2PA manifest validation FAILED.")
        else:
            checks_failed_or_unavailable.append(f"C2PA provenance credentials: {c2pa_status} (not proof of forgery).")

        # 2) Format-specific analysis
        if ext == ".pdf":
            pdf_findings, embedded_images, s_pdf, b_pdf = analyze_pdf_file(file_path)
            suspicious_indicators.extend(s_pdf)
            benign_observations.extend(b_pdf)
            metadata_findings = pdf_findings.get("metadata") or {}
            page_count = pdf_findings.get("page_count")
            text_status = pdf_findings.get("extracted_text_status", "EMPTY")
            char_count = int(pdf_findings.get("extracted_char_count") or 0)
            word_count = int(pdf_findings.get("extracted_word_count") or 0)
            text_excerpt = str(pdf_findings.get("text_excerpt") or "")
            full_text_for_ai = str(pdf_findings.pop("_full_text", "") or "")
            signature_status = str(pdf_findings.get("signature_status") or "MISSING")
            models_used.append({"model": "pypdf Structure Analyzer", "status": "Executed", "detail": f"{page_count or 0} page(s), {char_count} chars"})

            if pdf_findings.get("valid_pdf"):
                checks_passed.append("PDF container parsed successfully.")
            else:
                checks_failed_or_unavailable.append("PDF container parsing encountered errors.")

            if signature_status == "PRESENT_UNVERIFIED":
                checks_failed_or_unavailable.append("PDF digital signature detected, but full PKI chain validation is unavailable.")
            else:
                checks_failed_or_unavailable.append("No PDF digital signature present.")

            # Run OCR if scanned/no selectable text
            if text_status in {"SCANNED_NO_TEXT", "EMPTY", "PARTIAL"} and embedded_images:
                ocr_findings = run_ocr_on_images(embedded_images, tesseract_cmd=self.settings.tesseract_cmd)
                models_used.append({"model": "Tesseract OCR", "status": ocr_findings.get("status", "UNAVAILABLE"), "detail": ocr_findings.get("reason") or f"{ocr_findings.get('word_count', 0)} words"})
                if ocr_findings.get("status") == "EXTRACTED":
                    checks_passed.append("OCR text extraction succeeded on scanned PDF pages.")
                    ocr_full = str(ocr_findings.pop("_full_text", "") or "")
                    if len(ocr_full) > len(full_text_for_ai):
                        full_text_for_ai = ocr_full
                    if not text_excerpt:
                        text_excerpt = ocr_findings.get("text_excerpt", "")
                        char_count = int(ocr_findings.get("char_count") or 0)
                        word_count = int(ocr_findings.get("word_count") or 0)
                else:
                    ocr_findings.pop("_full_text", None)
                    checks_failed_or_unavailable.append(f"OCR extraction: {ocr_findings.get('status')} — {ocr_findings.get('reason') or 'Unavailable'}")
                    if ocr_findings.get("reason"):
                        warnings.append(str(ocr_findings["reason"]))

            # Document image forensics on embedded PDF images
            if embedded_images:
                image_forensics = analyze_document_images(embedded_images, source_label="pdf_image")
                suspicious_indicators.extend(image_forensics.get("visual_indicators", []))
                models_used.append({"model": "OpenCV/PIL Document Image Forensics (ELA/Noise)", "status": "Executed", "detail": f"{image_forensics['analyzed_count']} image(s) inspected"})
                if not image_forensics.get("visual_indicators"):
                    checks_passed.append("No pronounced ELA/noise anomalies detected in embedded PDF images.")

        elif ext == ".docx":
            docx_findings, embedded_images, s_docx, b_docx = analyze_docx_file(file_path)
            suspicious_indicators.extend(s_docx)
            benign_observations.extend(b_docx)
            metadata_findings = {
                **(docx_findings.get("core_properties") or {}),
                **{f"app.{k}": v for k, v in (docx_findings.get("app_properties") or {}).items()},
            }
            text_status = docx_findings.get("extracted_text_status", "EMPTY")
            char_count = int(docx_findings.get("extracted_char_count") or 0)
            word_count = int(docx_findings.get("extracted_word_count") or 0)
            text_excerpt = str(docx_findings.get("text_excerpt") or "")
            full_text_for_ai = str(docx_findings.pop("_full_text", "") or "")
            signature_status = str(docx_findings.get("signature_status") or "MISSING")
            models_used.append({"model": "python-docx + lxml OOXML Analyzer", "status": "Executed", "detail": f"{docx_findings.get('archive_entry_count', 0)} archive entries, {word_count} words"})

            if docx_findings.get("valid_docx"):
                checks_passed.append("DOCX OOXML archive and internal XML structure parsed cleanly.")
            else:
                checks_failed_or_unavailable.append("DOCX XML/ZIP structure contained parsing errors.")

            if signature_status == "PRESENT_UNVERIFIED":
                checks_failed_or_unavailable.append("OOXML digital signature detected, but full PKI chain validation is unavailable.")
            else:
                checks_failed_or_unavailable.append("No OOXML digital signature present.")

            if embedded_images:
                image_forensics = analyze_document_images(embedded_images, source_label="docx_media")
                suspicious_indicators.extend(image_forensics.get("visual_indicators", []))
                models_used.append({"model": "OpenCV/PIL Document Image Forensics (ELA/Noise)", "status": "Executed", "detail": f"{image_forensics['analyzed_count']} embedded media file(s) inspected"})
                if not image_forensics.get("visual_indicators"):
                    checks_passed.append("No pronounced ELA/noise anomalies detected in embedded DOCX media.")

        else:
            # PNG / JPG / WEBP / BMP / TIFF document image
            try:
                with Image.open(file_path) as im:
                    doc_img = im.convert("RGB").copy()
                embedded_images = [doc_img]
                page_count = 1
                metadata_findings = extract_pillow_exif(file_path)
                checks_passed.append("Document image decoded and inspected.")
            except Exception as exc:
                return AgentResultRecord(
                    investigation_id=investigation_id,
                    agent_id=self.agent_id,
                    agent_name=self.agent_name,
                    execution_status=ExecutionStatus.FAILED,
                    applicable=True,
                    finding_status=FindingSeverity.INCONCLUSIVE,
                    score=None,
                    summary=f"Could not decode document image '{file_path.name}': {exc}",
                    limitations=limitations,
                    error=str(exc),
                    started_at=started,
                    completed_at=utc_now_iso(),
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )

            ocr_findings = run_ocr_on_images(embedded_images, max_images=1, tesseract_cmd=self.settings.tesseract_cmd)
            models_used.append({"model": "Tesseract OCR", "status": ocr_findings.get("status", "UNAVAILABLE"), "detail": ocr_findings.get("reason") or f"{ocr_findings.get('word_count', 0)} words"})
            if ocr_findings.get("status") == "EXTRACTED":
                text_status = "EXTRACTED"
                char_count = int(ocr_findings.get("char_count") or 0)
                word_count = int(ocr_findings.get("word_count") or 0)
                text_excerpt = str(ocr_findings.get("text_excerpt") or "")
                full_text_for_ai = str(ocr_findings.pop("_full_text", "") or "")
                checks_passed.append("OCR text extraction succeeded on document image.")
            else:
                ocr_findings.pop("_full_text", None)
                text_status = "SCANNED_NO_TEXT" if ocr_findings.get("status") in {"UNAVAILABLE", "EMPTY"} else ocr_findings.get("status", "FAILED")
                checks_failed_or_unavailable.append(f"OCR extraction: {ocr_findings.get('status')} — {ocr_findings.get('reason') or 'Unavailable'}")
                if ocr_findings.get("reason"):
                    warnings.append(str(ocr_findings["reason"]))

            image_forensics = analyze_document_images(embedded_images, source_label="document_image", max_images=1)
            suspicious_indicators.extend(image_forensics.get("visual_indicators", []))
            models_used.append({"model": "OpenCV/PIL Document Image Forensics (ELA/Noise)", "status": "Executed", "detail": f"{image_forensics['analyzed_count']} image inspected"})
            if not image_forensics.get("visual_indicators"):
                checks_passed.append("No pronounced ELA or noise-residual anomalies detected in document image.")

        metadata_available = len(metadata_findings) > 0
        if metadata_available:
            checks_passed.append(f"Examined {len(metadata_findings)} metadata field(s).")
        else:
            checks_failed_or_unavailable.append("Document metadata was absent or stripped (not proof of forgery).")

        if text_status == "EXTRACTED" and ext in {".pdf", ".docx"}:
            checks_passed.append(f"Extracted {word_count} word(s) of selectable text.")

        # 3) SEPARATE task: AI-Generated Content Detection (Hello-SimpleAI/chatgpt-detector-roberta)
        # Never merged into Document Authenticity / Tampering verdict!
        ai_assessment = self.ai_text_detector.analyze_text(full_text_for_ai, unload_after=True)
        models_used.append(
            {
                "model": ai_assessment.model_name,
                "task": "ai_generated_text_detection",
                "status": (
                    "Executed"
                    if ai_assessment.status == "COMPLETED"
                    else ai_assessment.status
                ),
                "device": ai_assessment.execution_device or "unloaded",
                "detail": (
                    f"{ai_assessment.assessment} (raw AI={ai_assessment.raw_ai_score:.4f}, coverage={ai_assessment.text_coverage_percent}%)"
                    if ai_assessment.raw_ai_score is not None
                    else ai_assessment.assessment
                ),
            }
        )
        if ai_assessment.status in {"UNAVAILABLE", "ERROR", "INSUFFICIENT_TEXT"}:
            warnings.append(ai_assessment.explanation)

        # 4) Build mandatory DOCUMENT AUTHENTICITY ASSESSMENT & natural-language explanation
        assessment = build_authenticity_assessment(
            file_name=file_path.name,
            document_format=doc_fmt,
            metadata_available=metadata_available,
            extracted_text_status=text_status,
            signature_status=signature_status,
            c2pa_status=c2pa_status,
            ocr_findings=ocr_findings,
            suspicious_indicators=suspicious_indicators,
            checks_passed=checks_passed,
            checks_failed_or_unavailable=checks_failed_or_unavailable,
            limitations=limitations,
        )

        cls = assessment.classification
        if cls == "SUSPICIOUS":
            finding_status = FindingSeverity.SUSPICIOUS
        elif cls == "LIKELY AUTHENTIC":
            finding_status = FindingSeverity.VERIFIED
        else:
            finding_status = FindingSeverity.INCONCLUSIVE

        result = DocumentAnalysisResult(
            file_name=file_path.name,
            document_format=doc_fmt.upper(),
            file_size_bytes=file_size,
            sha256_hash=sha256_hex,
            extracted_text_status=text_status,
            extracted_char_count=char_count,
            extracted_word_count=word_count,
            text_excerpt=text_excerpt,
            page_count=page_count,
            metadata_findings=metadata_findings,
            pdf_findings=pdf_findings,
            docx_findings=docx_findings,
            ocr_findings=ocr_findings,
            image_forensics=image_forensics,
            signature_status=signature_status,
            c2pa_status=c2pa_status,
            c2pa_details=c2pa_details,
            suspicious_indicators=suspicious_indicators,
            benign_observations=benign_observations,
            classification=cls,
            authenticity_assessment=assessment,
            ai_content_assessment=ai_assessment,
            warnings=warnings,
            limitations=limitations,
        )

        combined_summary = f"{assessment.explanation} | AI-generated content check: {ai_assessment.assessment}."

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding_status,
            score=None,  # Deterministic forensic assessment; never invent a fake probability score
            calibrated_confidence=None,
            predicted_class=cls,
            summary=combined_summary,
            explanation=assessment.explanation,
            evidence=suspicious_indicators,
            models_used=models_used,
            details=result.model_dump(),
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
