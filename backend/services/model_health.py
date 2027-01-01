"""Model and dataset availability inspection backed by central ModelManager."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

from app.config import Settings, get_settings
from services.model_manager import get_model_manager


def check_external_tools(settings: Settings | None = None) -> Dict[str, Any]:
    """Verify availability and versions of external forensic binaries and Python libraries."""
    cfg = settings or get_settings()
    from agents.document_agent.ocr_analyzer import get_tesseract_info
    from agents.metadata_agent.exif_extractor import get_exiftool_info

    exif_info = get_exiftool_info(cfg.exiftool_path)
    tess_info = get_tesseract_info(cfg.tesseract_cmd)

    def _bin_ver(name: str, configured: str, ver_flag: str) -> Dict[str, Any]:
        exe = configured if (configured and Path(configured).is_file()) else shutil.which(name)
        if not exe:
            return {"available": False, "path": None, "version": None}
        try:
            proc = subprocess.run(
                [exe, ver_flag],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=8,
            )
            first = (proc.stdout or proc.stderr or "").splitlines()[0].strip() if (proc.stdout or proc.stderr) else None
            return {"available": True, "path": exe, "version": first}
        except Exception as exc:
            return {"available": True, "path": exe, "version": None, "error": str(exc)}

    ffmpeg_info = _bin_ver("ffmpeg", cfg.ffmpeg_path, "-version")
    ffprobe_info = _bin_ver("ffprobe", cfg.ffprobe_path, "-version")

    pkgs = {
        "pytesseract": importlib.util.find_spec("pytesseract") is not None,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "openai_whisper": importlib.util.find_spec("whisper") is not None,
        "librosa": importlib.util.find_spec("librosa") is not None,
        "mutagen": importlib.util.find_spec("mutagen") is not None,
        "c2pa": importlib.util.find_spec("c2pa") is not None,
        "open_clip": importlib.util.find_spec("open_clip") is not None,
        "imagehash": importlib.util.find_spec("imagehash") is not None,
        "faiss": importlib.util.find_spec("faiss") is not None,
        "pypdf": importlib.util.find_spec("pypdf") is not None,
        "python_docx": importlib.util.find_spec("docx") is not None,
        "reportlab": importlib.util.find_spec("reportlab") is not None,
        "opencv": importlib.util.find_spec("cv2") is not None,
        "pypdfium2": importlib.util.find_spec("pypdfium2") is not None,
        "pymupdf": importlib.util.find_spec("fitz") is not None,
    }
    return {
        "exiftool": exif_info,
        "tesseract": tess_info,
        "ffmpeg": ffmpeg_info,
        "ffprobe": ffprobe_info,
        "libraries": pkgs,
    }


def check_local_models(settings: Settings | None = None) -> Dict[str, Any]:
    """Return full lazy-loading model status (installed vs loaded vs error) plus tool health."""
    cfg = settings or get_settings()
    mgr = get_model_manager(cfg)
    status = mgr.get_status()
    status["tools"] = check_external_tools(cfg)
    return status


def check_dataset_readiness(settings: Settings | None = None) -> Dict[str, Any]:
    """Quick non-blocking summary of attached external datasets and indexes."""
    settings = settings or get_settings()
    ds_root = settings.datasets_dir
    kb_root = settings.knowledge_base_dir

    def count_files(folder: Path, exts: tuple[str, ...]) -> int:
        if not folder.exists():
            return 0
        ignored = {"dataset_config.json", "sample_metadata.json", "reference_index.json", "readme.md"}
        return sum(
            1
            for p in folder.rglob("*")
            if p.is_file() and p.name.lower() not in ignored and p.suffix.lower() in exts
        )

    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    kb_docs = count_files(kb_root / "documents", (".txt", ".md", ".json", ".jsonl", ".csv", ".pdf", ".docx"))
    faiss_ready = (kb_root / "faiss_index" / "index.faiss").is_file()
    bm25_ready = (kb_root / "bm25_index" / "bm25.pkl").is_file()

    # Check both source_images/originals AND source_images/Coverage/image (read-only!)
    src_originals = count_files(ds_root / "source_images" / "originals", img_exts)
    src_coverage = count_files(ds_root / "source_images" / "Coverage" / "image", img_exts)
    src_total = src_originals + src_coverage
    clip_index_ready = (ds_root / "source_images" / "clip_index.faiss").is_file()

    # Check metadata C2PA / EXIF test files (read-only!)
    meta_files = count_files(ds_root / "metadata", (".jpg", ".jpeg", ".png", ".mp4", ".pdf", ".json"))

    # Check claims datasets (read-only!)
    claims_csv_xlsx = count_files(ds_root / "claims", (".jsonl", ".json", ".csv", ".tsv", ".xlsx"))
    claims_images = count_files(ds_root / "claims", (".png", ".jpg", ".jpeg"))

    return {
        "image_eval": {
            "real": count_files(ds_root / "image" / "real", img_exts),
            "fake": count_files(ds_root / "image" / "fake", img_exts),
        },
        "video_eval": {
            "real": count_files(ds_root / "video" / "real", (".mp4", ".mov", ".avi", ".mkv")),
            "fake": count_files(ds_root / "video" / "fake", (".mp4", ".mov", ".avi", ".mkv")),
        },
        "audio_eval": {
            "real": count_files(ds_root / "audio" / "real", (".wav", ".flac", ".mp3", ".ogg", ".m4a")),
            "fake": count_files(ds_root / "audio" / "fake", (".wav", ".flac", ".mp3", ".ogg", ".m4a")),
        },
        "claims_eval": {
            "files": claims_csv_xlsx,
            "image_files": claims_images,
        },
        "metadata_eval": {
            "files": meta_files,
            "c2pa_testfiles_present": (ds_root / "metadata" / "public-testfiles-main").is_dir(),
        },
        "source_images": {
            "originals": src_total,
            "originals_dir_count": src_originals,
            "coverage_count": src_coverage,
            "clip_index_ready": clip_index_ready,
            "ready": src_total > 0,
        },
        "knowledge_base": {
            "documents": kb_docs,
            "faiss_ready": faiss_ready,
            "bm25_ready": bm25_ready,
            "ready": kb_docs > 0 or faiss_ready or bm25_ready,
        },
    }
