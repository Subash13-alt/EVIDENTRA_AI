"""JSON and PDF (ReportLab) forensic report generator for EVIDENTRA AI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from app.config import Settings, get_settings
from app.schemas import InvestigationDetail


class ReportService:
    """Generates structured JSON and ReportLab PDF investigation reports without fabricating missing fields."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def build_report_payload(self, detail: InvestigationDetail) -> Dict[str, Any]:
        agents_executed = []
        model_info = []
        errors = []
        warnings = list(detail.warnings)

        for agent_id in detail.agents:
            rec = detail.agent_results.get(agent_id)
            if not rec:
                continue
            agents_executed.append(
                {
                    "agent_id": rec.agent_id,
                    "agent_name": rec.agent_name,
                    "execution_status": rec.execution_status.value,
                    "finding_status": rec.finding_status.value,
                    "score": rec.score,
                    "summary": rec.summary,
                    "details": rec.details,
                    "limitations": rec.limitations,
                    "warnings": rec.warnings,
                    "artifacts": rec.artifacts,
                    "error": rec.error,
                }
            )
            for m in rec.models_used:
                model_info.append({"agent_id": rec.agent_id, **m})
            if rec.error:
                errors.append({"agent_id": rec.agent_id, "error": rec.error})
            warnings.extend(rec.warnings)

        # Deduplicate warnings preserving order
        seen_w = set()
        dedup_warnings = []
        for w in warnings:
            if w and w not in seen_w:
                seen_w.add(w)
                dedup_warnings.append(w)

        return {
            "investigation_id": detail.id,
            "file_name": detail.file,
            "media_type": detail.type.value,
            "file_size_bytes": detail.size,
            "sha256_hash": detail.sha256_hash if hasattr(detail, "sha256_hash") else detail.hash,
            "investigation_date": detail.date,
            "status": detail.status.value,
            "claim_text": detail.claim,
            "agent_counts": (
                detail.lead_report.get("agent_counts")
                or (detail.lead_report.get("fusion") or {}).get("agent_counts")
                or {}
            ),
            "agents_executed": agents_executed,
            "individual_agent_findings": {a["agent_id"]: a for a in agents_executed},
            "evidence_and_source_references": {
                "claim_rag": detail.agent_results.get("claim").details.get("retrieved_evidence", [])
                if detail.agent_results.get("claim")
                else [],
                "claim_source": detail.agent_results.get("claim").details.get("claim_source", "none")
                if detail.agent_results.get("claim")
                else "none",
                "claim_results": detail.agent_results.get("claim").details.get("claim_results", [])
                if detail.agent_results.get("claim")
                else [],
                "claim_unavailable_checks": detail.agent_results.get("claim").details.get("unavailable_checks", [])
                if detail.agent_results.get("claim")
                else [],
                "source_finder": detail.agent_results.get("source").details.get("matches", [])
                if detail.agent_results.get("source")
                else [],
                "source_clip_matches": detail.agent_results.get("source").details.get("clip_matches", [])
                if detail.agent_results.get("source")
                else [],
                "source_opencv_matches": detail.agent_results.get("source").details.get("opencv_matches", [])
                if detail.agent_results.get("source")
                else [],
                "metadata": detail.agent_results.get("metadata").details
                if detail.agent_results.get("metadata")
                else {},
                "metadata_missing_fields": detail.agent_results.get("metadata").details.get("missing_fields", [])
                if detail.agent_results.get("metadata")
                else [],
                "metadata_suspicious_inconsistencies": detail.agent_results.get("metadata").details.get("suspicious_inconsistencies", [])
                if detail.agent_results.get("metadata")
                else [],
                "metadata_unavailable_checks": detail.agent_results.get("metadata").details.get("unavailable_checks", [])
                if detail.agent_results.get("metadata")
                else [],
            },
            "provenance_and_claim_assessments": detail.lead_report.get("provenance_and_claim_assessments", {}),
            "c2pa_provenance": (
                detail.lead_report.get("c2pa_provenance")
                or (
                    {
                        "status": detail.agent_results.get("metadata").details.get("c2pa_status"),
                        **(detail.agent_results.get("metadata").details.get("c2pa_details") or {}),
                    }
                    if detail.agent_results.get("metadata") and detail.agent_results.get("metadata").details.get("c2pa_status")
                    else None
                )
            ),
            "ai_generated_content_assessment": (
                detail.agent_results.get("document").details.get("ai_content_assessment")
                if detail.agent_results.get("document") and detail.agent_results.get("document").details
                else detail.lead_report.get("ai_generated_content_assessment")
            ),
            "document_authenticity_assessment": (
                detail.agent_results.get("document").details.get("authenticity_assessment")
                if detail.agent_results.get("document") and detail.agent_results.get("document").details
                else detail.lead_report.get("document_authenticity_assessment")
            ),
            "model_information": model_info,
            "warnings_and_limitations": dedup_warnings,
            "agent_errors": errors,
            "lead_agent_conclusion": {
                "classification": detail.classification.value,
                "verdict_badge": detail.verdict,
                "conflict_detected": detail.conflict_detected,
                "stage2_triggered": detail.stage2_triggered,
                **detail.lead_report,
            },
            "reviewer_decision": {
                "review_status": detail.review,
                "override_verdict": detail.override,
                "review_note": detail.review_note,
            },
            "audit_trail": [e.model_dump() for e in detail.audit],
            "legal_disclaimer": (
                "EVIDENTRA AI outputs are investigative assessments with documented model limitations. "
                "This system is not legally certified or court-admissible without independent forensic validation."
            ),
        }

    def save_json_report(self, detail: InvestigationDetail) -> Path:
        payload = self.build_report_payload(detail)
        out = self.settings.reports_dir / "json" / f"{detail.id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def generate_pdf_report(self, detail: InvestigationDetail) -> Path:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        payload = self.build_report_payload(detail)
        out = self.settings.reports_dir / "pdf" / f"{detail.id}.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(str(out), pagesize=A4, title=f"EVIDENTRA AI Report - {detail.id}")
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph(f"EVIDENTRA AI — Forensic Investigation Report", styles["Title"]))
        story.append(Paragraph(f"Investigation ID: <b>{payload['investigation_id']}</b>", styles["Normal"]))
        story.append(Spacer(1, 10))

        meta_rows = [
            ["Field", "Value"],
            ["File Name", str(payload["file_name"])],
            ["Media Type", str(payload["media_type"])],
            ["Size (bytes)", str(payload["file_size_bytes"])],
            ["SHA-256", str(payload["sha256_hash"])],
            ["Date (UTC)", str(payload["investigation_date"])],
            ["Status", str(payload["status"])],
            ["Lead Classification", str(payload["lead_agent_conclusion"].get("classification", "Inconclusive"))],
            ["Reviewer Decision", str(payload["reviewer_decision"]["review_status"])],
        ]
        table = Table(meta_rows, colWidths=[140, 360])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1729")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 14))

        story.append(Paragraph("Lead Agent Conclusion", styles["Heading2"]))
        lead_summary = payload["lead_agent_conclusion"].get("summary") or "No Lead Agent summary recorded."
        story.append(Paragraph(lead_summary.replace("\n", "<br/>"), styles["Normal"]))
        counts = payload.get("agent_counts") or {}
        if counts:
            story.append(Spacer(1, 6))
            story.append(Paragraph("<b>Specialist Execution Breakdown:</b>", styles["Normal"]))
            cnt_rows = [
                ["Total", "Applicable", "Completed", "Inconclusive", "Not Applicable", "Unavailable", "Failed"],
                [
                    str(counts.get("total_specialist_agents", 7)),
                    str(counts.get("applicable_agents", 0)),
                    str(counts.get("completed_agents", 0)),
                    str(counts.get("inconclusive_agents", 0)),
                    str(counts.get("not_applicable_agents", 0)),
                    str(counts.get("unavailable_agents", 0)),
                    str(counts.get("failed_agents", 0)),
                ],
            ]
            cnt_tbl = Table(cnt_rows, colWidths=[55, 70, 72, 75, 85, 75, 55])
            cnt_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1729")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(cnt_tbl)
        reasoning = (payload["lead_agent_conclusion"].get("fusion") or {}).get("reasoning_steps") or []
        if reasoning:
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>Classification Rationale:</b>", styles["Normal"]))
            for r_step in reasoning:
                story.append(Paragraph(f"• {r_step}", styles["Normal"]))
        story.append(Spacer(1, 10))

        ai_assess = payload.get("ai_generated_content_assessment")
        if isinstance(ai_assess, dict) and ai_assess:
            story.append(Paragraph("AI-GENERATED CONTENT ASSESSMENT", styles["Heading2"]))
            raw_sc = ai_assess.get("raw_ai_score")
            sc_txt = f"{raw_sc:.4f} (uncalibrated)" if isinstance(raw_sc, (int, float)) else "N/A"
            cov_txt = (
                f"{ai_assess.get('text_coverage_percent')}% ({ai_assess.get('chunks_analyzed', 0)}/{ai_assess.get('total_chunks', 0)} chunks)"
                if ai_assess.get("text_coverage_percent") is not None
                else "N/A"
            )
            ai_rows = [
                ["Field", "Assessment"],
                ["Assessment", str(ai_assess.get("assessment", "Inconclusive"))],
                ["Detector Status", str(ai_assess.get("status", "UNKNOWN"))],
                ["Model Name", str(ai_assess.get("model_name", "Hello-SimpleAI/chatgpt-detector-roberta"))],
                ["Raw Model Prediction", str(ai_assess.get("predicted_label") or "N/A")],
                ["Raw AI Score", sc_txt],
                ["Text Coverage", cov_txt],
            ]
            ai_tbl = Table(ai_rows, colWidths=[150, 350])
            ai_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1729")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                )
            )
            story.append(ai_tbl)
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Explanation:</b> {ai_assess.get('explanation', '')}", styles["Normal"]))
            for title, key in [
                ("Supporting Findings", "supporting_findings"),
                ("Detection Limitations", "limitations"),
            ]:
                items = ai_assess.get(key) or []
                if items:
                    story.append(Paragraph(f"<b>{title}:</b>", styles["Normal"]))
                    for it in items:
                        story.append(Paragraph(f"• {it}", styles["Normal"]))
            story.append(Spacer(1, 10))

        doc_assess = payload.get("document_authenticity_assessment")
        if isinstance(doc_assess, dict) and doc_assess:
            story.append(Paragraph("DOCUMENT AUTHENTICITY ASSESSMENT", styles["Heading2"]))
            da_rows = [
                ["Field", "Assessment"],
                ["Document Name", str(doc_assess.get("document_name", "N/A"))],
                ["Format", str(doc_assess.get("document_format", "N/A"))],
                ["Final Classification", str(doc_assess.get("classification", "INCONCLUSIVE"))],
                ["Evidence Strength", str(doc_assess.get("evidence_strength", "N/A"))],
            ]
            da_tbl = Table(da_rows, colWidths=[150, 350])
            da_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1729")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                )
            )
            story.append(da_tbl)
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Explanation:</b> {doc_assess.get('explanation', '')}", styles["Normal"]))
            for title, key in [
                ("Main Findings", "main_findings"),
                ("Suspicious Indicators", "suspicious_indicators"),
                ("Checks Passed", "checks_passed"),
                ("Checks Failed or Unavailable", "checks_failed_or_unavailable"),
                ("Limitations", "limitations"),
            ]:
                items = doc_assess.get(key) or []
                if items:
                    story.append(Paragraph(f"<b>{title}:</b>", styles["Normal"]))
                    for it in items:
                        story.append(Paragraph(f"• {it}", styles["Normal"]))
            story.append(Spacer(1, 10))

        c2pa_prov = payload.get("c2pa_provenance")
        if isinstance(c2pa_prov, dict) and c2pa_prov.get("status"):
            story.append(Paragraph("C2PA CONTENT CREDENTIALS & PROVENANCE", styles["Heading2"]))
            sig_info = c2pa_prov.get("signature_info") or {}
            c2pa_rows = [
                ["Field", "Value"],
                ["C2PA Status", str(c2pa_prov.get("status"))],
                ["Manifest Present", str(c2pa_prov.get("manifest_present"))],
                ["Signature Valid", str(c2pa_prov.get("signature_valid"))],
                ["Certificate Trust", str(c2pa_prov.get("certificate_trust") or "N/A")],
                ["Claim Generator / App", str(c2pa_prov.get("claim_generator") or c2pa_prov.get("application") or "N/A")],
                ["Signer / Issuer", str(sig_info.get("issuer") or "N/A")],
                ["Signing Time", str(sig_info.get("time") or "N/A")],
                ["AI Generation Asserted", "Yes" if c2pa_prov.get("ai_generative_assertion") else "No"],
            ]
            c2pa_tbl = Table(c2pa_rows, colWidths=[155, 345])
            c2pa_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1729")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                )
            )
            story.append(c2pa_tbl)
            story.append(Spacer(1, 5))
            if c2pa_prov.get("reason"):
                story.append(Paragraph(f"<b>Assessment:</b> {c2pa_prov['reason']}", styles["Normal"]))
            acts = c2pa_prov.get("actions") or []
            if acts:
                act_txt = "; ".join(
                    f"{a.get('action')}" + (f" ({a.get('software_agent')})" if a.get("software_agent") else "")
                    for a in acts[:6]
                )
                story.append(Paragraph(f"<b>Recorded Actions:</b> {act_txt}", styles["Normal"]))
            if c2pa_prov.get("authenticity_caveat"):
                story.append(Paragraph(f"<i>{c2pa_prov['authenticity_caveat']}</i>", styles["Normal"]))
            story.append(Spacer(1, 10))

        story.append(Paragraph("Specialist Agent Findings", styles["Heading2"]))
        for agent in payload["agents_executed"]:
            score_txt = f"{agent['score']:.3f}" if isinstance(agent.get("score"), (int, float)) else "N/A"
            story.append(
                Paragraph(
                    f"<b>{agent['agent_name']}</b> [{agent['execution_status']} | {agent['finding_status']} | score={score_txt}]",
                    styles["Heading3"],
                )
            )
            det = agent.get("details") or {}
            expl = det.get("explanation") or agent.get("summary") or "No summary recorded."
            story.append(Paragraph(expl, styles["Normal"]))
            unavail = det.get("unavailable_checks") or []
            if unavail and agent.get("execution_status") != "Not Applicable":
                story.append(Paragraph(f"<i>Technical notes:</i> {'; '.join(str(u) for u in unavail)}", styles["Normal"]))
            if agent.get("error"):
                story.append(Paragraph(f"<i>Error: {agent['error']}</i>", styles["Normal"]))
            story.append(Spacer(1, 6))

        if payload["warnings_and_limitations"]:
            story.append(Paragraph("Warnings & Limitations", styles["Heading2"]))
            for w in payload["warnings_and_limitations"]:
                story.append(Paragraph(f"• {w}", styles["Normal"]))
            story.append(Spacer(1, 8))

        story.append(Paragraph("Forensic Integrity Disclaimer", styles["Heading2"]))
        story.append(Paragraph(payload["legal_disclaimer"], styles["Normal"]))

        doc.build(story)
        return out
