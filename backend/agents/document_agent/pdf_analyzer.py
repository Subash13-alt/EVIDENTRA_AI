"""PDF structural, metadata, text, embedded-image, and digital-signature analyzer."""
from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


def _parse_pdf_date(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if s.startswith("D:"):
        s = s[2:]
    digits = re.sub(r"[^0-9]", "", s[:14])
    for fmt, ln in (("%Y%m%d%H%M%S", 14), ("%Y%m%d%H%M", 12), ("%Y%m%d", 8)):
        if len(digits) >= ln:
            try:
                return datetime.strptime(digits[:ln], fmt)
            except ValueError:
                continue
    return None


def analyze_pdf_file(path: Path) -> Tuple[Dict[str, Any], List[Image.Image], List[Dict[str, Any]], List[str]]:
    """Inspect a PDF file deterministically via pypdf + raw byte structure checks.

    Returns (pdf_findings, embedded_images, suspicious_indicators, benign_observations).
    """
    from pypdf import PdfReader

    raw_bytes = path.read_bytes()
    eof_count = raw_bytes.count(b"%%EOF")
    has_js = bool(re.search(rb"/(JavaScript|JS)\b", raw_bytes))
    has_open_action = bool(re.search(rb"/(OpenAction|AA)\b", raw_bytes))
    has_embedded_files = bool(re.search(rb"/EmbeddedFiles\b", raw_bytes))
    has_sig_marker = bool(re.search(rb"/Type\s*/Sig\b", raw_bytes)) or (b"/ByteRange" in raw_bytes and b"/Contents" in raw_bytes)
    has_xfa = b"/XFA" in raw_bytes
    header_line = raw_bytes[:16].decode("latin-1", errors="replace").strip()

    suspicious: List[Dict[str, Any]] = []
    benign: List[str] = []
    embedded_images: List[Image.Image] = []

    try:
        reader = PdfReader(str(path), strict=False)
    except Exception as exc:
        return (
            {
                "valid_pdf": False,
                "header": header_line,
                "error": f"PDF parsing failed: {exc}",
                "eof_marker_count": eof_count,
            },
            [],
            [{"type": "corrupt_pdf_structure", "severity": "medium", "description": f"PDF parser reported structural error: {exc}"}],
            [],
        )

    encrypted = bool(reader.is_encrypted)
    if encrypted:
        try:
            reader.decrypt("")
        except Exception:
            pass

    page_count = len(reader.pages)
    meta_raw = reader.metadata or {}
    meta: Dict[str, str] = {}
    for k, v in meta_raw.items():
        if v is not None and str(v).strip():
            meta[str(k).lstrip("/")] = str(v).strip()[:240]

    creator = meta.get("Creator", "")
    producer = meta.get("Producer", "")
    creation_raw = meta.get("CreationDate", "")
    mod_raw = meta.get("ModDate", "")
    c_dt = _parse_pdf_date(creation_raw)
    m_dt = _parse_pdf_date(mod_raw)

    # Extract text and collect embedded images + page geometry
    page_texts: List[str] = []
    page_sizes = set()
    total_embedded_img_objs = 0
    for pidx, page in enumerate(reader.pages):
        try:
            txt = (page.extract_text() or "").strip()
        except Exception:
            txt = ""
        page_texts.append(txt)
        try:
            mb = page.mediabox
            page_sizes.add((round(float(mb.width), 1), round(float(mb.height), 1)))
        except Exception:
            pass
        if len(embedded_images) < 5:
            try:
                for img_file in getattr(page, "images", []):
                    total_embedded_img_objs += 1
                    if len(embedded_images) < 5:
                        with Image.open(io.BytesIO(img_file.data)) as im:
                            embedded_images.append(im.convert("RGB").copy())
            except Exception:
                pass

    full_text = "\n\n".join(t for t in page_texts if t)
    chars = len(full_text)
    words = len(full_text.split()) if full_text else 0
    is_scanned_likely = (chars < 40 and (total_embedded_img_objs > 0 or len(embedded_images) > 0))

    # Signature detection (honest: presence check, no fake crypto validation)
    sig_fields = []
    try:
        fields = reader.get_fields() or {}
        for fname, fval in fields.items():
            if isinstance(fval, dict) and str(fval.get("/FT", "")) == "/Sig":
                sig_fields.append(fname)
    except Exception:
        pass

    if sig_fields or has_sig_marker:
        signature_status = "PRESENT_UNVERIFIED"
        benign.append(
            f"PDF digital signature field marker detected ({len(sig_fields) or 'marker'}); "
            "cryptographic certificate-chain validation requires a PDF trust-store verifier (e.g. pyHanko)."
        )
    else:
        signature_status = "MISSING"
        benign.append("No embedded PDF digital signature present (missing signature alone is NOT proof of forgery).")

    # Structural anomaly checks (conservative, evidence-based)
    if eof_count > 1:
        suspicious.append(
            {
                "type": "incremental_updates",
                "severity": "medium",
                "description": (
                    f"PDF contains {eof_count} '%%EOF' markers, indicating incremental save/modification updates "
                    "after initial creation (can be legitimate form filling/signing, or post-hoc editing)."
                ),
            }
        )
    if c_dt and m_dt and m_dt < c_dt:
        suspicious.append(
            {
                "type": "timestamp_reversal",
                "severity": "high",
                "description": f"PDF modification date ({mod_raw}) precedes creation date ({creation_raw}).",
            }
        )
    if has_js:
        suspicious.append(
            {
                "type": "embedded_javascript",
                "severity": "medium",
                "description": "PDF contains embedded JavaScript (/JS or /JavaScript) action markers.",
            }
        )
    if has_open_action:
        suspicious.append(
            {
                "type": "automatic_open_action",
                "severity": "low",
                "description": "PDF defines an automatic open/additional action (/OpenAction or /AA).",
            }
        )
    if has_embedded_files:
        benign.append("PDF includes embedded file attachments (/EmbeddedFiles).")
    if has_xfa:
        benign.append("PDF uses dynamic XFA form XML.")
    if len(page_sizes) > 2:
        benign.append(f"PDF mixes {len(page_sizes)} distinct page dimensions.")
    if not meta:
        benign.append("PDF document metadata dictionary is empty (common after export/sanitization; NOT proof of forgery).")
    elif creator or producer:
        benign.append(f"PDF authoring tags present (Creator='{creator or 'UNKNOWN'}', Producer='{producer or 'UNKNOWN'}').")
    if is_scanned_likely:
        benign.append("PDF appears to be scanned/image-based (minimal embedded text with page images).")

    # Determine extracted text status
    if not full_text and encrypted:
        text_status = "FAILED"
    elif is_scanned_likely:
        text_status = "SCANNED_NO_TEXT"
    elif chars == 0:
        text_status = "EMPTY"
    elif chars < 120 and total_embedded_img_objs > 0:
        text_status = "PARTIAL"
    else:
        text_status = "EXTRACTED"

    findings = {
        "valid_pdf": True,
        "header": header_line,
        "encrypted": encrypted,
        "page_count": page_count,
        "page_sizes": [f"{w}x{h}pt" for w, h in sorted(page_sizes)][:6],
        "eof_marker_count": eof_count,
        "incremental_updates_detected": eof_count > 1,
        "has_javascript": has_js,
        "has_open_action": has_open_action,
        "has_embedded_files": has_embedded_files,
        "has_xfa": has_xfa,
        "signature_status": signature_status,
        "signature_fields": sig_fields,
        "embedded_image_count": max(total_embedded_img_objs, len(embedded_images)),
        "is_scanned_likely": is_scanned_likely,
        "extracted_text_status": text_status,
        "extracted_char_count": chars,
        "extracted_word_count": words,
        "text_excerpt": full_text[:800],
        "_full_text": full_text,
        "metadata": meta,
    }
    return findings, embedded_images, suspicious, benign
