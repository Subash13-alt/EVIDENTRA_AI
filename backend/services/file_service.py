"""Secure file upload validation, magic-byte signature verification, and SHA-256 preservation."""
from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Dict, Tuple

from fastapi import UploadFile

from app.config import Settings, get_settings
from app.schemas import MediaModality


EXTENSION_MODALITY: Dict[str, MediaModality] = {
    ".png": MediaModality.IMAGE,
    ".jpg": MediaModality.IMAGE,
    ".jpeg": MediaModality.IMAGE,
    ".webp": MediaModality.IMAGE,
    ".bmp": MediaModality.IMAGE,
    ".tif": MediaModality.IMAGE,
    ".tiff": MediaModality.IMAGE,
    ".mp4": MediaModality.VIDEO,
    ".mov": MediaModality.VIDEO,
    ".avi": MediaModality.VIDEO,
    ".mkv": MediaModality.VIDEO,
    ".wav": MediaModality.AUDIO,
    ".mp3": MediaModality.AUDIO,
    ".flac": MediaModality.AUDIO,
    ".ogg": MediaModality.AUDIO,
    ".m4a": MediaModality.AUDIO,
    ".pdf": MediaModality.DOCUMENT,
    ".docx": MediaModality.DOCUMENT,
}

MODALITY_SUBDIR: Dict[MediaModality, str] = {
    MediaModality.IMAGE: "images",
    MediaModality.VIDEO: "videos",
    MediaModality.AUDIO: "audios",
    MediaModality.DOCUMENT: "documents",
}


class FileValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, or magic-byte verification."""


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_filename(filename: str) -> str:
    name = Path(filename or "evidence").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned[:160] or "evidence.bin"


def verify_file_signature(header: bytes, ext: str) -> bool:
    """Validate magic bytes against declared extension to prevent spoofed file types."""
    if len(header) < 4:
        return False

    if ext == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    if ext == ".bmp":
        return header.startswith(b"BM")
    if ext in {".tif", ".tiff"}:
        return header.startswith(b"II*\x00") or header.startswith(b"MM\x00*")
    if ext in {".mp4", ".mov", ".m4a"}:
        # ISO BMFF / QuickTime container: 'ftyp' at offset 4 or QuickTime atoms ('moov', 'mdat', 'wide', 'free')
        return len(header) >= 8 and header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
    if ext == ".avi":
        return header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if ext == ".mkv":
        return header.startswith(b"\x1a\x45\xdf\xa3")
    if ext == ".wav":
        return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".mp3":
        return header.startswith(b"ID3") or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0)
    if ext == ".flac":
        return header.startswith(b"fLaC")
    if ext == ".ogg":
        return header.startswith(b"OggS")
    if ext == ".pdf":
        return header.startswith(b"%PDF-")
    if ext == ".docx":
        return header.startswith(b"PK\x03\x04")
    return False


class FileService:
    """Manages immutable evidence ingestion and artifact storage."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def save_upload(self, upload: UploadFile, investigation_id: str) -> Tuple[Path, str, int, MediaModality, str]:
        """Validate, stream-hash, and persist uploaded evidence unmodified."""
        safe_name = sanitize_filename(upload.filename or "evidence")
        ext = Path(safe_name).suffix.lower()
        if ext not in EXTENSION_MODALITY:
            raise FileValidationError(
                f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(EXTENSION_MODALITY))}."
            )

        modality = EXTENSION_MODALITY[ext]
        raw_bytes = await upload.read()
        size = len(raw_bytes)
        if size == 0:
            raise FileValidationError("Uploaded file is empty.")
        if size > self.settings.max_upload_bytes:
            raise FileValidationError(
                f"File size ({size / (1024 * 1024):.1f} MB) exceeds {self.settings.max_upload_mb} MB limit."
            )
        if not verify_file_signature(raw_bytes[:16], ext):
            raise FileValidationError(
                f"File signature does not match declared '{ext}' format. Upload rejected for forensic integrity."
            )

        sha256_hex = compute_sha256_bytes(raw_bytes)
        target_dir = self.settings.uploads_dir / MODALITY_SUBDIR[modality]
        target_dir.mkdir(parents=True, exist_ok=True)
        unique_name = f"{investigation_id}_{uuid.uuid4().hex[:8]}_{safe_name}"
        dest = target_dir / unique_name
        dest.write_bytes(raw_bytes)
        return dest, safe_name, size, modality, sha256_hex
