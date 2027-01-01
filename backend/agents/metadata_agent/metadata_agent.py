"""Metadata Analysis Agent coordinator (Agent 5).

Uses deterministic tools (ExifTool when available, Pillow/Mutagen/FFprobe fallbacks, c2pa-python).
Explicitly distinguishes VALID, INVALID, MISSING, MARKER_DETECTED_UNVERIFIED, and UNAVAILABLE C2PA states.
Missing metadata is NEVER treated as proof of manipulation.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from agents.metadata_agent.c2pa_checker import inspect_c2pa_credentials
from agents.metadata_agent.exif_extractor import (
    extract_audio_tags,
    extract_document_metadata,
    extract_ffprobe_metadata,
    extract_pillow_exif,
    get_exiftool_info,
    run_exiftool,
)
from agents.metadata_agent.file_analyzer import analyze_file_properties
from agents.metadata_agent.hash_generator import compute_file_hashes
from agents.metadata_agent.schemas import MetadataAnalysisResult
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso


class MetadataAnalysisAgent:
    """Specialist Agent 5: EXIF, container, C2PA, and SHA-256 provenance inspection."""

    agent_id = "metadata"
    agent_name = "Metadata & Provenance"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def analyze_file(
        self,
        file_path: Optional[Path],
        text_claim: str = "",
        investigation_id: str = "standalone",
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "Missing EXIF, device, or C2PA metadata alone is NEVER proof of manipulation (social platforms routinely strip headers).",
            "Metadata tags can be stripped or rewritten legitimately during transcoding or screenshot capture.",
        ]

        if file_path is None or not file_path.exists():
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NOT_APPLICABLE",
                summary="Text-only submission; no binary file headers or C2PA manifest present.",
                models_used=[{"model": "SHA-256", "status": "Executed", "detail": "Text payload hashed"}],
                details={
                    "file_name": "Text claim",
                    "c2pa_status": "MISSING",
                    "device_make_model": "UNKNOWN",
                    "software_tag": "UNKNOWN",
                },
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        hashes = compute_file_hashes(file_path)
        exif_ok, exif_fields = run_exiftool(file_path, self.settings.exiftool_path)
        exif_info = get_exiftool_info(self.settings.exiftool_path) if exif_ok else {}
        exif_source = (
            f"exiftool ({exif_info.get('version')})"
            if exif_ok and exif_info.get("version")
            else ("exiftool" if exif_ok else "python-fallback")
        )
        unavailable_checks: list[str] = []
        fallback_notes: list[str] = []
        if not exif_ok:
            exif_fields = {
                **extract_pillow_exif(file_path),
                **extract_audio_tags(file_path),
                **extract_document_metadata(file_path),
            }
            fallback_notes.append("Metadata fallback used (Pillow/Mutagen/pypdf/python-docx/FFprobe).")
            unavailable_checks.append("ExifTool unavailable; Python fallback readers used.")

        container = extract_ffprobe_metadata(file_path, self.settings.ffprobe_path)
        if not container and file_path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            unavailable_checks.append("FFprobe container metadata reader returned no format data.")

        c2pa_status, c2pa_details = inspect_c2pa_credentials(file_path)
        props = analyze_file_properties(file_path, exif_fields, container)

        # Warnings strictly for real runtime/integrity anomalies — NOT noisy install instructions
        warnings: list[str] = []
        suspicious_items: list[str] = list(props["suspicious_inconsistencies"])
        missing_items: list[str] = list(props["missing_fields"])
        benign_items: list[str] = list(fallback_notes) + list(props["benign_observations"])
        if exif_ok and exif_fields.get("GPSLatitude") is not None and exif_fields.get("GPSLongitude") is not None:
            benign_items.append(
                f"GPS coordinates present: {exif_fields.get('GPSLatitude')}, {exif_fields.get('GPSLongitude')}."
            )

        if c2pa_status == "MISSING":
            missing_items.append("Embedded C2PA Content Credentials are absent (NOT proof of AI generation, manipulation, or forgery).")
        elif c2pa_status == "UNAVAILABLE":
            unavailable_checks.append(f"C2PA verification unavailable: {c2pa_details.get('reason') or 'unsupported format'}")
        elif c2pa_status == "INVALID":
            suspicious_items.append(
                c2pa_details.get("reason")
                or "Embedded C2PA credential failed cryptographic validation (possible post-signing modification)."
            )
            warnings.append("Embedded C2PA credential failed cryptographic validation (possible post-signing modification).")
        elif c2pa_status == "VERIFIED":
            cert_trust = c2pa_details.get("certificate_trust")
            if cert_trust == "UNTRUSTED_OR_SELF_SIGNED":
                benign_items.append(
                    "C2PA manifest signature is cryptographically intact, though signing certificate is untrusted/self-signed."
                )
            else:
                benign_items.append("C2PA manifest signature and certificate chain verified.")
            if c2pa_details.get("ai_generative_assertion"):
                benign_items.append(
                    f"C2PA manifest explicitly asserts AI/algorithmic content ({', '.join(c2pa_details.get('ai_source_types') or [])})."
                )

        # Honest status classification:
        # - SUSPICIOUS only for genuine inconsistencies (INVALID C2PA, magic-byte mismatch, impossible timestamps)
        # - VERIFIED only for intact C2PA manifest WITHOUT an AI-generation assertion (never implies full authenticity!)
        # - INCONCLUSIVE for MISSING, UNAVAILABLE, or neutral metadata (NEVER contributes suspicious votes!)
        if c2pa_status == "INVALID" or suspicious_items:
            finding_status = FindingSeverity.SUSPICIOUS
            pred_class = "C2PA_INVALID" if c2pa_status == "INVALID" else "METADATA_INCONSISTENCY"
        elif c2pa_status == "VERIFIED" and c2pa_details.get("ai_generative_assertion"):
            finding_status = FindingSeverity.INCONCLUSIVE
            pred_class = "C2PA_VERIFIED_AI_ASSERTED"
        elif c2pa_status == "VERIFIED":
            finding_status = FindingSeverity.VERIFIED
            pred_class = "C2PA_VERIFIED"
        else:
            finding_status = FindingSeverity.INCONCLUSIVE
            pred_class = "INSUFFICIENT_METADATA" if not exif_fields else "METADATA_PRESENT_NO_C2PA"

        evidence = [
            {"type": "sha256", "value": hashes["sha256"]},
            {"type": "magic_signature", "value": "VALID" if props["magic_signature_valid"] else "MISMATCH", "detail": props["magic_signature_note"]},
            {
                "type": "c2pa_status",
                "value": c2pa_status,
                "manifest_present": c2pa_details.get("manifest_present"),
                "signature_valid": c2pa_details.get("signature_valid"),
                "certificate_trust": c2pa_details.get("certificate_trust"),
                "application": c2pa_details.get("application"),
                "ai_generative_assertion": c2pa_details.get("ai_generative_assertion"),
                "detail": c2pa_details.get("reason") or c2pa_details.get("validation_state"),
            },
            {"type": "device", "value": props["device_make_model"]},
            {"type": "software", "value": props["software_tag"]},
        ]

        if finding_status == FindingSeverity.SUSPICIOUS:
            explanation = (
                f"Metadata & Provenance flagged SUSPICIOUS inconsistencies using {exif_source} ({len(exif_fields)} tag(s)) "
                f"and c2pa-python (C2PA={c2pa_status}): {'; '.join(suspicious_items)} "
                f"SHA-256={hashes['sha256'][:12]}…. Missing tags or absent C2PA alone were NOT treated as proof of forgery."
            )
        elif c2pa_status == "VERIFIED" and c2pa_details.get("ai_generative_assertion"):
            explanation = (
                f"Metadata & Provenance verified embedded C2PA signature (C2PA=VERIFIED, "
                f"trust={c2pa_details.get('certificate_trust')}) via {exif_source} ({len(exif_fields)} tag(s)), "
                f"and the manifest explicitly asserts AI/algorithmic generation "
                f"({', '.join(c2pa_details.get('ai_source_types') or [])}). "
                "Signature validity confirms manifest integrity, NOT camera-captured authenticity."
            )
        elif c2pa_status == "VERIFIED":
            trust_note = (
                " (signing certificate untrusted/self-signed)"
                if c2pa_details.get("certificate_trust") == "UNTRUSTED_OR_SELF_SIGNED"
                else ""
            )
            explanation = (
                f"Metadata & Provenance verified embedded C2PA manifest integrity (C2PA=VERIFIED{trust_note}) "
                f"with {exif_source} ({len(exif_fields)} tag(s), SHA-256={hashes['sha256'][:12]}…). "
                f"Header magic bytes match '{file_path.suffix.lower()}'. "
                "Note: valid C2PA credentials confirm integrity since signing, not guaranteed scene authenticity."
            )
        else:
            miss_note = (
                f"{len(missing_items)} metadata/provenance field(s) were absent (missing metadata or C2PA is NOT proof of forgery)."
                if missing_items
                else "No suspicious inconsistencies were detected."
            )
            explanation = (
                f"Metadata & Provenance returned INCONCLUSIVE (no proof of tampering or verified provenance). "
                f"Extractor: {exif_source} ({len(exif_fields)} tag(s)); Device: {props['device_make_model']}; "
                f"Software: {props['software_tag']}; C2PA: {c2pa_status}; SHA-256={hashes['sha256'][:12]}…. {miss_note}"
            )

        analysis = MetadataAnalysisResult(
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            sha256_hash=hashes["sha256"],
            mime_guess=props["mime_guess"],
            magic_signature_valid=props["magic_signature_valid"],
            exif_source=exif_source,
            exif_fields=exif_fields,
            media_container=container.get("format", {}) if isinstance(container, dict) else {},
            timestamps=props["timestamps"],
            device_make_model=props["device_make_model"],
            software_tag=props["software_tag"],
            c2pa_status=c2pa_status,
            c2pa_details=c2pa_details,
            missing_fields=missing_items,
            benign_observations=benign_items,
            suspicious_inconsistencies=suspicious_items,
            metadata_anomalies=list(suspicious_items),
            unavailable_checks=unavailable_checks,
            explanation=explanation,
            warnings=warnings,
            limitations=limitations,
        )

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding_status,
            score=None,
            predicted_class=pred_class,
            summary=explanation,
            evidence=evidence,
            models_used=[
                {"model": f"Metadata ({exif_source})", "status": "Executed", "detail": f"{len(exif_fields)} tags inspected"},
                {"model": c2pa_details.get("library", "C2PA Inspector"), "status": "Executed", "detail": f"C2PA status: {c2pa_status}"},
            ],
            details=analysis.model_dump(),
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
