"""File-level forensic property, magic-byte & metadata consistency analyzer.

Strictly separates:
- missing_fields: Absent metadata tags (NEVER proof of forgery).
- benign_observations: Common editing/transcoding software hints (not proof of forgery).
- suspicious_inconsistencies: Genuine deterministic contradictions (magic-byte mismatch,
  modification earlier than creation, or far-future creation timestamp).
"""
from __future__ import annotations

import mimetypes
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


EDITING_SOFTWARE_HINTS = (
    "photoshop",
    "premiere",
    "after effects",
    "ffmpeg",
    "lavf",
    "gimp",
    "capcut",
    "audacity",
    "canva",
    "lightroom",
)


def validate_magic_signature(path: Path) -> Tuple[bool, str]:
    """Check whether file header bytes match the declared file extension."""
    ext = path.suffix.lower()
    try:
        with path.open("rb") as f:
            head = f.read(16)
    except Exception as exc:
        return False, f"Could not read file header: {exc}"

    if not head:
        return False, "File is empty (0 bytes)."

    if ext in {".jpg", ".jpeg"}:
        ok = head.startswith(b"\xff\xd8\xff")
    elif ext == ".png":
        ok = head.startswith(b"\x89PNG\r\n\x1a\n")
    elif ext == ".gif":
        ok = head.startswith((b"GIF87a", b"GIF89a"))
    elif ext == ".bmp":
        ok = head.startswith(b"BM")
    elif ext in {".tif", ".tiff"}:
        ok = head.startswith((b"II*\x00", b"MM\x00*"))
    elif ext == ".webp":
        ok = head.startswith(b"RIFF") and head[8:12] == b"WEBP"
    elif ext == ".pdf":
        ok = head.startswith(b"%PDF-")
    elif ext == ".docx":
        ok = head.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"))
    elif ext == ".wav":
        ok = head.startswith(b"RIFF") and head[8:12] == b"WAVE"
    elif ext == ".flac":
        ok = head.startswith(b"fLaC")
    elif ext == ".ogg":
        ok = head.startswith(b"OggS")
    elif ext == ".mp3":
        ok = head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    elif ext in {".mp4", ".mov", ".m4a"}:
        ok = len(head) >= 8 and head[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}
    elif ext == ".avi":
        ok = head.startswith(b"RIFF") and head[8:12] == b"AVI "
    elif ext == ".mkv":
        ok = head.startswith(b"\x1a\x45\xdf\xa3")
    else:
        return True, f"No strict magic-byte rule defined for extension '{ext or 'none'}'."

    if ok:
        return True, f"Header signature matches declared '{ext}' format."
    return False, f"Header magic bytes ({head[:8].hex()}) do NOT match declared extension '{ext}' (possible renamed/spoofed file or corruption)."


def _parse_timestamp(raw: Any) -> Optional[datetime]:
    s = str(raw or "").strip()
    if not s:
        return None
    # PDF date format: D:YYYYMMDDHHmmSS...
    m = re.match(r"^D:(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?", s)
    if m:
        try:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hh = int(m.group(4) or 0)
            mm = int(m.group(5) or 0)
            ss = int(m.group(6) or 0)
            return datetime(y, mo, d, hh, mm, ss, tzinfo=timezone.utc)
        except ValueError:
            return None
    # EXIF format: YYYY:MM:DD HH:MM:SS
    m = re.match(r"^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})", s)
    if m:
        try:
            return datetime(*(int(g) for g in m.groups()), tzinfo=timezone.utc)
        except ValueError:
            return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def analyze_file_properties(
    path: Path,
    exif_fields: Dict[str, Any],
    container: Dict[str, Any],
) -> Dict[str, Any]:
    stat = path.stat()
    mime, _ = mimetypes.guess_type(str(path))
    magic_ok, magic_note = validate_magic_signature(path)

    timestamps: Dict[str, str] = {
        "file_modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }
    for key in ("DateTimeOriginal", "CreateDate", "ModifyDate", "DateTime", "creation_time", "CreationDate", "ModDate"):
        if key in exif_fields:
            timestamps[key] = str(exif_fields[key])

    fmt_tags = (container.get("format") or {}).get("tags") or {}
    if "creation_time" in fmt_tags:
        timestamps["container_creation_time"] = str(fmt_tags["creation_time"])

    make = str(exif_fields.get("Make") or "").strip()
    model = str(exif_fields.get("Model") or "").strip()
    device = f"{make} {model}".strip() or "UNKNOWN"

    software = str(
        exif_fields.get("Software")
        or exif_fields.get("CreatorTool")
        or exif_fields.get("Producer")
        or fmt_tags.get("encoder")
        or exif_fields.get("tag.TSSE")
        or ""
    ).strip() or "UNKNOWN"

    missing_fields: List[str] = []
    benign_observations: List[str] = []
    suspicious_inconsistencies: List[str] = []

    if not magic_ok:
        suspicious_inconsistencies.append(magic_note)

    if not exif_fields and not fmt_tags:
        missing_fields.append("EXIF/container metadata tags are absent (common after messaging apps or web uploads strip headers; NOT proof of forgery).")
    if device == "UNKNOWN":
        missing_fields.append("Camera/device make & model metadata is absent (NOT proof of forgery).")
    if software == "UNKNOWN":
        missing_fields.append("Software/encoder metadata tag is absent (NOT proof of forgery).")
    if not any(k in timestamps for k in ("DateTimeOriginal", "CreateDate", "CreationDate", "container_creation_time")):
        missing_fields.append("Embedded creation timestamp is unavailable (NOT proof of forgery).")

    if software != "UNKNOWN" and any(h in software.lower() for h in EDITING_SOFTWARE_HINTS):
        benign_observations.append(
            f"Software/encoder tag indicates post-processing or transcoding ('{software}'). This is common and NOT proof of forgery."
        )

    # Deterministic timestamp consistency checks
    created_dt = (
        _parse_timestamp(timestamps.get("DateTimeOriginal"))
        or _parse_timestamp(timestamps.get("CreateDate"))
        or _parse_timestamp(timestamps.get("CreationDate"))
        or _parse_timestamp(timestamps.get("container_creation_time"))
    )
    modified_dt = (
        _parse_timestamp(timestamps.get("ModifyDate"))
        or _parse_timestamp(timestamps.get("ModDate"))
    )
    now_utc = datetime.now(timezone.utc)
    if created_dt and created_dt > now_utc + timedelta(days=1):
        suspicious_inconsistencies.append(
            f"Embedded creation timestamp ({created_dt.isoformat()}) is in the future relative to current UTC time (possible clock skew or tampered metadata)."
        )
    if created_dt and modified_dt and modified_dt < created_dt - timedelta(minutes=5):
        suspicious_inconsistencies.append(
            f"Embedded modification timestamp ({modified_dt.isoformat()}) precedes creation timestamp ({created_dt.isoformat()})."
        )

    return {
        "mime_guess": mime or "application/octet-stream",
        "magic_signature_valid": magic_ok,
        "magic_signature_note": magic_note,
        "timestamps": timestamps,
        "device_make_model": device,
        "software_tag": software,
        "missing_fields": missing_fields,
        "benign_observations": benign_observations,
        "suspicious_inconsistencies": suspicious_inconsistencies,
        # Backwards-compatible field: strictly genuine inconsistencies only
        "anomalies": list(suspicious_inconsistencies),
    }
