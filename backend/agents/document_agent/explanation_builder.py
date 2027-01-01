"""Dynamic natural-language explanation builder for DOCUMENT AUTHENTICITY ASSESSMENT.

Strictly derives every sentence from actual forensic findings. Never invents evidence,
never claims certainty, and never flags missing metadata, failed OCR, unusual formatting,
or common editors as proof of forgery.
"""
from __future__ import annotations

from typing import Any, Dict, List

from agents.document_agent.schemas import DocumentAuthenticityAssessment


def build_authenticity_assessment(
    *,
    file_name: str,
    document_format: str,
    metadata_available: bool,
    extracted_text_status: str,
    signature_status: str,
    c2pa_status: str,
    ocr_findings: Dict[str, Any] | None,
    suspicious_indicators: List[Dict[str, Any]],
    checks_passed: List[str],
    checks_failed_or_unavailable: List[str],
    limitations: List[str],
) -> DocumentAuthenticityAssessment:
    """Compute final classification (LIKELY AUTHENTIC | SUSPICIOUS | INCONCLUSIVE) + explanation."""
    high_flags = [i for i in suspicious_indicators if i.get("severity") == "high"]
    med_flags = [i for i in suspicious_indicators if i.get("severity") == "medium"]
    low_flags = [i for i in suspicious_indicators if i.get("severity") == "low"]

    ocr_issue = bool(ocr_findings and ocr_findings.get("status") in {"UNAVAILABLE", "FAILED", "POOR_QUALITY", "EMPTY"})
    missing_core_evidence = (
        not metadata_available
        and c2pa_status in {"MISSING", "UNKNOWN", "UNAVAILABLE"}
        and signature_status in {"MISSING", "UNKNOWN"}
        and extracted_text_status in {"SCANNED_NO_TEXT", "EMPTY", "FAILED"}
    )

    # Combined conservative decision logic
    if high_flags or len(med_flags) >= 2:
        classification = "SUSPICIOUS"
        evidence_strength = "Moderate" if len(high_flags) >= 1 or len(med_flags) >= 2 else "Limited"
    elif med_flags and len(low_flags) >= 1:
        classification = "SUSPICIOUS"
        evidence_strength = "Limited"
    elif med_flags:
        # Single medium indicator (e.g. incremental updates alone) can be legitimate -> SUSPICIOUS only if truly anomalous
        single_type = med_flags[0].get("type", "")
        if single_type in {"embedded_javascript", "embedded_vba_macros", "ooxml_xml_errors", "corrupt_pdf_structure", "corrupt_docx_archive"}:
            classification = "SUSPICIOUS"
            evidence_strength = "Limited"
        else:
            classification = "INCONCLUSIVE"
            evidence_strength = "Limited"
    elif missing_core_evidence or (extracted_text_status in {"SCANNED_NO_TEXT", "FAILED"} and ocr_issue):
        classification = "INCONCLUSIVE"
        evidence_strength = "Insufficient"
    elif not checks_passed:
        classification = "INCONCLUSIVE"
        evidence_strength = "Insufficient"
    else:
        classification = "LIKELY AUTHENTIC"
        evidence_strength = "Strong" if c2pa_status == "VERIFIED" else ("Moderate" if metadata_available and extracted_text_status == "EXTRACTED" else "Limited")

    susp_descriptions = [str(i.get("description", "")) for i in suspicious_indicators if i.get("description")]

    # Build grounded main findings
    main_findings: List[str] = []
    main_findings.append(f"Format inspected: {document_format.upper()}.")
    main_findings.append(f"Text extraction status: {extracted_text_status}.")
    main_findings.append(f"Metadata availability: {'Available' if metadata_available else 'Insufficient/absent'}.")
    main_findings.append(f"Digital signature / C2PA: Signature={signature_status}, C2PA={c2pa_status}.")
    if ocr_findings and ocr_findings.get("status") not in {None, "NOT_APPLICABLE"}:
        main_findings.append(f"OCR status: {ocr_findings.get('status')}.")
    if suspicious_indicators:
        main_findings.append(f"Identified {len(suspicious_indicators)} structural, metadata, or visual indicator(s) for review.")
    else:
        main_findings.append("No significant structural or metadata tampering indicators were triggered.")

    # Dynamically construct natural-language explanation strictly from actual findings
    if classification == "LIKELY AUTHENTIC":
        passed_bits = []
        if extracted_text_status in {"EXTRACTED", "PARTIAL"}:
            passed_bits.append("extracted content")
        passed_bits.append("available document structure")
        if metadata_available:
            passed_bits.append("examined metadata")
        if c2pa_status == "VERIFIED":
            passed_bits.append("C2PA provenance manifest")
        joined_bits = ", ".join(passed_bits[:-1]) + f" and {passed_bits[-1]}" if len(passed_bits) > 1 else passed_bits[0]
        extra = ""
        if not metadata_available:
            extra = " Note that metadata was absent or stripped, which reduces evidence strength but is not proof of forgery."
        explanation = (
            f"The document is classified as Likely Authentic because the {joined_bits} show no significant inconsistencies. "
            f"No clear signs of manipulation were detected in the checks performed.{extra} "
            "However, this does not guarantee that the document is genuine."
        )
    elif classification == "SUSPICIOUS":
        reasons = "; ".join(susp_descriptions[:4])
        explanation = (
            f"The document is classified as Suspicious because the analysis identified potential signs of manipulation, "
            f"including: {reasons}. These inconsistencies require further verification. "
            "The findings indicate possible document tampering but do not independently establish forgery."
        )
    else:
        reasons_list: List[str] = []
        if extracted_text_status == "SCANNED_NO_TEXT":
            reasons_list.append("no selectable text layer was present in the scanned document")
        elif extracted_text_status in {"EMPTY", "FAILED"}:
            reasons_list.append(f"text extraction returned {extracted_text_status}")
        if ocr_findings and ocr_findings.get("status") in {"UNAVAILABLE", "FAILED", "POOR_QUALITY"}:
            reasons_list.append(
                "Tesseract OCR is unavailable on this system"
                if ocr_findings.get("status") == "UNAVAILABLE"
                else f"OCR reported {ocr_findings.get('status').lower()}"
            )
        if not metadata_available:
            reasons_list.append("document metadata was missing or stripped")
        if signature_status in {"MISSING", "UNKNOWN"} and c2pa_status in {"MISSING", "UNKNOWN"}:
            reasons_list.append("no digital signature or C2PA credential was present")
        for m in med_flags:
            reasons_list.append(m.get("description", ""))
        reason_text = "; ".join(r for r in reasons_list if r) or "key provenance checks were unavailable"
        explanation = (
            f"The document is classified as Inconclusive because the available evidence is insufficient to determine its authenticity. "
            f"Specifically: {reason_text}. "
            "Additional evidence or a higher-quality original document may be required."
        )

    return DocumentAuthenticityAssessment(
        document_name=file_name,
        document_format=document_format.upper(),
        classification=classification,
        evidence_strength=evidence_strength,
        main_findings=main_findings,
        suspicious_indicators=susp_descriptions,
        checks_passed=checks_passed,
        checks_failed_or_unavailable=checks_failed_or_unavailable,
        limitations=limitations,
        explanation=explanation,
    )
