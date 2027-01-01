"""DOCX text, properties, OOXML internal structure, and embedded-media analyzer."""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lxml import etree
from PIL import Image


def _parse_iso_dt(val: Any) -> Optional[datetime]:
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    if not val:
        return None
    s = str(val).strip().rstrip("Z")
    try:
        return datetime.fromisoformat(s).replace(tzinfo=None)
    except Exception:
        return None


def analyze_docx_file(path: Path) -> Tuple[Dict[str, Any], List[Image.Image], List[Dict[str, Any]], List[str]]:
    """Inspect a DOCX file using python-docx + direct OOXML ZIP/XML parsing.

    Returns (docx_findings, embedded_images, suspicious_indicators, benign_observations).
    """
    from docx import Document

    suspicious: List[Dict[str, Any]] = []
    benign: List[str] = []
    embedded_images: List[Image.Image] = []

    if not zipfile.is_zipfile(str(path)):
        return (
            {"valid_docx": False, "error": "File is not a valid OOXML ZIP archive."},
            [],
            [{"type": "corrupt_docx_archive", "severity": "medium", "description": "DOCX file failed ZIP container verification."}],
            [],
        )

    # 1) Direct OOXML structure inspection
    entries: List[str] = []
    xml_parse_errors: List[str] = []
    tracked_insertions = 0
    tracked_deletions = 0
    external_rels: List[str] = []
    has_macros = False
    has_comments = False
    has_embeddings = False
    app_props: Dict[str, str] = {}
    font_names = set()
    excessive_font_switch_paras = 0
    media_names: List[str] = []

    with zipfile.ZipFile(str(path), "r") as zf:
        entries = zf.namelist()
        has_macros = any("vbaproject.bin" in n.lower() for n in entries)
        has_comments = any("word/comments.xml" in n.lower() for n in entries)
        has_embeddings = any(n.lower().startswith("word/embeddings/") for n in entries)
        media_names = [n for n in entries if n.lower().startswith("word/media/")]

        # Parse core XML parts for structural anomalies
        for member in ("word/document.xml", "docProps/app.xml", "docProps/core.xml"):
            if member not in entries:
                continue
            try:
                root = etree.fromstring(zf.read(member))
            except Exception as exc:
                xml_parse_errors.append(f"{member}: {exc}")
                continue

            if member == "word/document.xml":
                ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                tracked_insertions = len(root.findall(".//w:ins", ns))
                tracked_deletions = len(root.findall(".//w:del", ns))
                for p_el in root.findall(".//w:p", ns):
                    p_fonts = set()
                    for rf in p_el.findall(".//w:rFonts", ns):
                        f_name = rf.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ascii") or rf.get(
                            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}hAnsi"
                        )
                        if f_name:
                            font_names.add(f_name)
                            p_fonts.add(f_name)
                    if len(p_fonts) >= 4:
                        excessive_font_switch_paras += 1

            elif member == "docProps/app.xml":
                for child in root:
                    tag = etree.QName(child).localname
                    if child.text and child.text.strip():
                        app_props[tag] = child.text.strip()[:120]

        # Inspect relationships for external targets
        for name in entries:
            if name.endswith(".rels"):
                try:
                    rel_root = etree.fromstring(zf.read(name))
                    for rel in rel_root:
                        if rel.attrib.get("TargetMode") == "External":
                            external_rels.append(f"{name} -> {rel.attrib.get('Target', '')[:120]}")
                except Exception:
                    continue

        # Extract up to 5 embedded images for visual forensics
        for mn in media_names:
            if len(embedded_images) >= 5:
                break
            try:
                with Image.open(io.BytesIO(zf.read(mn))) as im:
                    embedded_images.append(im.convert("RGB").copy())
            except Exception:
                continue

    # 2) Extract text and core properties using python-docx
    core_meta: Dict[str, Any] = {}
    full_text = ""
    para_count = 0
    table_count = 0
    try:
        doc = Document(str(path))
        cp = doc.core_properties
        core_meta = {
            "title": (cp.title or "").strip(),
            "author": (cp.author or "").strip(),
            "last_modified_by": (cp.last_modified_by or "").strip(),
            "subject": (cp.subject or "").strip(),
            "created": cp.created.isoformat() if cp.created else "",
            "modified": cp.modified.isoformat() if cp.modified else "",
            "last_printed": cp.last_printed.isoformat() if cp.last_printed else "",
            "revision": cp.revision,
        }
        core_meta = {k: v for k, v in core_meta.items() if v not in ("", None)}

        text_parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        para_count = len(doc.paragraphs)
        table_count = len(doc.tables)
        for tbl in doc.tables:
            for row in tbl.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    text_parts.append(row_txt)
        for sec in doc.sections:
            for hf in (sec.header, sec.footer):
                hf_txt = " ".join(p.text.strip() for p in hf.paragraphs if p.text.strip())
                if hf_txt:
                    text_parts.append(hf_txt)
        full_text = "\n".join(text_parts)
    except Exception as exc:
        xml_parse_errors.append(f"python-docx: {exc}")

    # 3) Check internal digital signatures (OOXML xmlsignatures)
    has_ooxml_sig = any("_xmlsignatures" in n.lower() for n in entries)
    signature_status = "PRESENT_UNVERIFIED" if has_ooxml_sig else "MISSING"
    if has_ooxml_sig:
        benign.append("OOXML digital signature part (_xmlsignatures/) found; full PKI trust verification requires an external cert store.")
    else:
        benign.append("No embedded OOXML digital signature present (not proof of forgery).")

    # 4) Forensic consistency rules (never flag common editors or missing metadata!)
    c_dt = _parse_iso_dt(core_meta.get("created"))
    m_dt = _parse_iso_dt(core_meta.get("modified"))
    rev = core_meta.get("revision")

    if xml_parse_errors:
        suspicious.append(
            {
                "type": "ooxml_xml_errors",
                "severity": "medium",
                "description": f"Internal OOXML parsing error(s) detected: {'; '.join(xml_parse_errors[:3])}.",
            }
        )
    if c_dt and m_dt and m_dt < c_dt:
        suspicious.append(
            {
                "type": "timestamp_reversal",
                "severity": "high",
                "description": f"DOCX modified timestamp ({core_meta.get('modified')}) precedes created timestamp ({core_meta.get('created')}).",
            }
        )
    if has_macros:
        suspicious.append(
            {
                "type": "embedded_vba_macros",
                "severity": "medium",
                "description": "DOCX package contains embedded VBA macro binary (vbaProject.bin), unexpected in standard .docx files.",
            }
        )
    if tracked_insertions > 0 or tracked_deletions > 0:
        suspicious.append(
            {
                "type": "tracked_changes_present",
                "severity": "low",
                "description": (
                    f"Residual tracked changes found in word/document.xml ({tracked_insertions} insertion(s), "
                    f"{tracked_deletions} deletion(s)). May reflect normal review history or unaccepted edits."
                ),
            }
        )
    if external_rels:
        suspicious.append(
            {
                "type": "external_relationships",
                "severity": "low",
                "description": f"DOCX references {len(external_rels)} external target(s) (e.g. hyperlinks or remotely linked resources).",
            }
        )

    author = str(core_meta.get("author") or "")
    last_by = str(core_meta.get("last_modified_by") or "")
    if author and last_by and author.lower() != last_by.lower():
        benign.append(f"Document created by '{author}' and last modified by '{last_by}' (multi-author editing is common).")
    if rev is not None:
        benign.append(f"DOCX revision counter: {rev}.")
    if has_comments:
        benign.append("Document contains residual review comments (word/comments.xml).")
    if has_embeddings:
        benign.append("Document contains embedded OLE objects (word/embeddings/).")
    if excessive_font_switch_paras > 0:
        benign.append(
            f"{excessive_font_switch_paras} paragraph(s) use 4+ distinct fonts (formatting variation alone is NOT proof of tampering)."
        )
    if app_props.get("Application"):
        benign.append(f"Editing application reported as '{app_props['Application']}'. Common editors are normal.")
    if not core_meta:
        benign.append("DOCX core properties are empty/stripped (insufficient metadata, NOT proof of forgery).")

    chars = len(full_text)
    words = len(full_text.split()) if full_text else 0
    text_status = "EXTRACTED" if chars > 0 else "EMPTY"

    findings = {
        "valid_docx": len(xml_parse_errors) == 0,
        "archive_entry_count": len(entries),
        "paragraph_count": para_count,
        "table_count": table_count,
        "embedded_media_count": len(media_names),
        "embedded_media_names": media_names[:10],
        "has_macros": has_macros,
        "has_comments": has_comments,
        "has_embeddings": has_embeddings,
        "tracked_insertions": tracked_insertions,
        "tracked_deletions": tracked_deletions,
        "external_relationships": external_rels[:10],
        "unique_fonts": sorted(font_names)[:15],
        "excessive_font_switch_paragraphs": excessive_font_switch_paras,
        "xml_parse_errors": xml_parse_errors,
        "signature_status": signature_status,
        "core_properties": core_meta,
        "app_properties": app_props,
        "extracted_text_status": text_status,
        "extracted_char_count": chars,
        "extracted_word_count": words,
        "text_excerpt": full_text[:800],
        "_full_text": full_text,
    }
    return findings, embedded_images, suspicious, benign
