"""EXIF, container, and audio tag extraction via ExifTool + Python fallbacks."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image


COMMON_EXIFTOOL_NAMES = ("exiftool.exe", "exiftool(-k).exe", "exiftool")


def find_exiftool_binary(configured_path: str = "") -> Optional[str]:
    candidates: List[str] = []
    if configured_path:
        candidates.append(configured_path)
    env_path = os.environ.get("EXIFTOOL_PATH", "").strip()
    if env_path:
        candidates.append(env_path)
    try:
        from app.config import get_settings

        s_path = (get_settings().exiftool_path or "").strip()
        if s_path:
            candidates.append(s_path)
    except Exception:
        pass
    for c in candidates:
        p = Path(c)
        try:
            if p.is_file():
                return str(p)
            if p.is_dir():
                for name in COMMON_EXIFTOOL_NAMES:
                    cand = p / name
                    if cand.is_file():
                        return str(cand)
        except OSError:
            continue
    exe = shutil.which("exiftool") or shutil.which("exiftool(-k)")
    if exe:
        return exe
    backend_root = Path(__file__).resolve().parent.parent.parent
    search_dirs: List[Path] = [
        backend_root / "tools",
        backend_root / "bin",
        Path(r"C:\ExifTool"),
        Path(r"C:\Program Files\ExifTool"),
        Path(r"C:\Program Files (x86)\ExifTool"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        search_dirs.append(Path(local_app) / "Programs" / "ExifTool")
    for folder in search_dirs:
        for name in COMMON_EXIFTOOL_NAMES:
            cand = folder / name
            if cand.is_file():
                return str(cand)
    return None


def get_exiftool_info(exiftool_path: str = "") -> Dict[str, Any]:
    """Verify ExifTool executable availability and version safely (shell=False)."""
    exe = find_exiftool_binary(exiftool_path)
    if not exe:
        return {"available": False, "path": None, "version": None, "error": "ExifTool executable not configured or not found."}
    try:
        proc = subprocess.run(
            [exe, "-ver"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=10,
        )
        ver = proc.stdout.strip() if proc.returncode == 0 else None
        if ver:
            return {"available": True, "path": exe, "version": ver, "error": None}
        return {"available": False, "path": exe, "version": None, "error": (proc.stderr or "Non-zero exit from ExifTool.").strip()[:200]}
    except Exception as exc:
        return {"available": False, "path": exe, "version": None, "error": str(exc)}


def run_exiftool(path: Path, exiftool_path: str = "") -> Tuple[bool, Dict[str, Any]]:
    exe = find_exiftool_binary(exiftool_path)
    if not exe:
        return False, {}
    try:
        proc = subprocess.run(
            [exe, "-j", "-n", "-charset", "utf8", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return True, data[0]
    except Exception:
        pass
    return False, {}


def extract_document_metadata(path: Path) -> Dict[str, Any]:
    """Python fallback metadata extraction for PDF and DOCX documents."""
    ext = path.suffix.lower()
    out: Dict[str, Any] = {}
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            out["PageCount"] = len(reader.pages)
            out["Encrypted"] = bool(reader.is_encrypted)
            meta = reader.metadata or {}
            for k, v in meta.items():
                if v is not None and str(v).strip():
                    clean_k = str(k).lstrip("/")
                    out[clean_k] = str(v)[:200]
            if "Producer" in out and "Software" not in out:
                out["Software"] = out["Producer"]
            if "CreationDate" in out and "CreateDate" not in out:
                out["CreateDate"] = out["CreationDate"]
            if "ModDate" in out and "ModifyDate" not in out:
                out["ModifyDate"] = out["ModDate"]
        except Exception:
            pass
    elif ext == ".docx":
        try:
            from docx import Document

            doc = Document(str(path))
            cp = doc.core_properties
            mapping = {
                "Author": cp.author,
                "Title": cp.title,
                "Subject": cp.subject,
                "Creator": cp.last_modified_by,
                "CreateDate": cp.created.isoformat() if cp.created else None,
                "ModifyDate": cp.modified.isoformat() if cp.modified else None,
                "Revision": cp.revision,
                "Category": cp.category,
            }
            for k, v in mapping.items():
                if v is not None and str(v).strip():
                    out[k] = str(v)[:200]
        except Exception:
            pass
    return out


def extract_pillow_exif(path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        with Image.open(path) as img:
            if img.info:
                for k, v in img.info.items():
                    if k in {"icc_profile", "exif"}:
                        continue
                    out[f"info.{k}"] = str(v)[:200]
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    out[name] = str(val)[:200]
    except Exception:
        pass
    return out


def extract_ffprobe_metadata(path: Path, ffprobe_path: str = "") -> Dict[str, Any]:
    exe = ffprobe_path or shutil.which("ffprobe")
    if not exe:
        return {}
    try:
        proc = subprocess.run(
            [exe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    return {}


def extract_audio_tags(path: Path) -> Dict[str, Any]:
    try:
        from mutagen import File as MutagenFile

        mf = MutagenFile(str(path))
        if not mf:
            return {}
        tags: Dict[str, Any] = {}
        if mf.info:
            tags["length_sec"] = round(float(getattr(mf.info, "length", 0.0)), 3)
            tags["bitrate"] = getattr(mf.info, "bitrate", None)
            tags["sample_rate"] = getattr(mf.info, "sample_rate", None)
            tags["channels"] = getattr(mf.info, "channels", None)
        if mf.tags:
            for k in list(mf.tags.keys())[:20]:
                tags[f"tag.{k}"] = str(mf.tags[k])[:200]
        return tags
    except Exception:
        return {}
