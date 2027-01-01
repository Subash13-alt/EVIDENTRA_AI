"""OCR wrapper using Tesseract OCR when available (graceful fallback if unavailable)."""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image


COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def find_tesseract_binary(configured_path: str = "") -> Optional[str]:
    candidates: List[str] = []
    if configured_path:
        candidates.append(configured_path)
    env_path = os.environ.get("TESSERACT_CMD", "").strip()
    if env_path:
        candidates.append(env_path)
    try:
        from app.config import get_settings

        s_path = (get_settings().tesseract_cmd or "").strip()
        if s_path:
            candidates.append(s_path)
    except Exception:
        pass
    for p in candidates:
        try:
            if os.path.isfile(p):
                return p
        except OSError:
            continue
    exe = shutil.which("tesseract")
    if exe:
        return exe
    local_app = os.environ.get("LOCALAPPDATA")
    fallback_paths = list(COMMON_TESSERACT_PATHS)
    if local_app:
        fallback_paths.append(os.path.join(local_app, "Programs", "Tesseract-OCR", "tesseract.exe"))
    for p in fallback_paths:
        if os.path.isfile(p):
            return p
    return None


def get_tesseract_info(configured_path: str = "") -> Dict[str, Any]:
    """Verify Tesseract executable availability, version, and pytesseract wrapper status."""
    import importlib.util

    has_pytess = importlib.util.find_spec("pytesseract") is not None
    exe = find_tesseract_binary(configured_path)
    if not exe:
        return {
            "available": False,
            "path": None,
            "version": None,
            "pytesseract_installed": has_pytess,
            "error": "Tesseract executable not configured or not found.",
        }
    if has_pytess:
        try:
            import pytesseract  # type: ignore

            pytesseract.pytesseract.tesseract_cmd = exe
        except Exception:
            pass
    try:
        proc = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=10,
        )
        first_line = (proc.stdout or proc.stderr or "").splitlines()[0].strip() if (proc.stdout or proc.stderr) else ""
        if proc.returncode == 0 and first_line:
            return {
                "available": True,
                "path": exe,
                "version": first_line,
                "pytesseract_installed": has_pytess,
                "engine": "pytesseract" if has_pytess else "tesseract-cli",
                "error": None,
            }
        return {
            "available": False,
            "path": exe,
            "version": None,
            "pytesseract_installed": has_pytess,
            "error": first_line or "Non-zero exit from Tesseract.",
        }
    except Exception as exc:
        return {
            "available": False,
            "path": exe,
            "version": None,
            "pytesseract_installed": has_pytess,
            "error": str(exc),
        }


def _run_tesseract_cli(exe: str, image: Image.Image, lang: str = "eng") -> Dict[str, Any]:
    """Run Tesseract OCR (pytesseract when installed, else direct safe CLI) with TSV word confidences."""
    try:
        import pytesseract  # type: ignore

        pytesseract.pytesseract.tesseract_cmd = exe
        tsv_data = pytesseract.image_to_data(
            image.convert("RGB"),
            lang=lang,
            config="--psm 3",
            output_type=pytesseract.Output.STRING,
            timeout=30,
        )
        engine_used = "pytesseract"
    except ImportError:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            image.convert("RGB").save(tmp_path, format="PNG")
            proc = subprocess.run(
                [exe, str(tmp_path), "stdout", "-l", lang, "--psm", "3", "tsv"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=30,
            )
            if proc.returncode != 0:
                return {
                    "status": "FAILED",
                    "available": True,
                    "engine": "tesseract-cli",
                    "text": "",
                    "word_count": 0,
                    "mean_confidence": None,
                    "poor_quality": True,
                    "reason": (proc.stderr or "Tesseract CLI exited with non-zero status.").strip()[:300],
                }
            tsv_data = proc.stdout
            engine_used = "tesseract-cli"
        except Exception as exc:
            return {
                "status": "FAILED",
                "available": True,
                "engine": "tesseract-cli",
                "text": "",
                "word_count": 0,
                "mean_confidence": None,
                "poor_quality": True,
                "reason": f"OCR execution failed: {exc}",
            }
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        return {
            "status": "FAILED",
            "available": True,
            "engine": "pytesseract",
            "text": "",
            "word_count": 0,
            "mean_confidence": None,
            "poor_quality": True,
            "reason": f"OCR execution failed: {exc}",
        }

    words: List[str] = []
    confs: List[float] = []
    reader = csv.DictReader(io.StringIO(tsv_data), delimiter="\t")
    for row in reader:
        txt = (row.get("text") or "").strip()
        conf_str = (row.get("conf") or "").strip()
        try:
            conf = float(conf_str)
        except ValueError:
            conf = -1.0
        if txt and conf >= 0:
            words.append(txt)
            confs.append(conf)
    joined = " ".join(words)
    mean_conf = round(sum(confs) / len(confs), 2) if confs else None
    poor = (mean_conf is not None and mean_conf < 55.0) or len(words) < 3
    return {
        "status": "POOR_QUALITY" if poor and words else ("EXTRACTED" if words else "EMPTY"),
        "available": True,
        "engine": engine_used,
        "text": joined,
        "char_count": len(joined),
        "word_count": len(words),
        "mean_confidence": mean_conf,
        "poor_quality": poor,
        "reason": (
            "OCR extracted text with low confidence; scan may be blurry, skewed, or low-resolution."
            if poor and words
            else "No readable text detected by OCR."
            if not words
            else None
        ),
    }


def run_ocr_on_images(
    images: List[Image.Image],
    max_images: int = 5,
    tesseract_cmd: str = "",
    lang: str = "eng",
) -> Dict[str, Any]:
    """Run Tesseract OCR over up to `max_images` document/scanned-page images."""
    if not images:
        return {
            "status": "NOT_APPLICABLE",
            "available": find_tesseract_binary(tesseract_cmd) is not None,
            "pages_processed": 0,
            "text_excerpt": "",
            "char_count": 0,
            "word_count": 0,
            "mean_confidence": None,
            "poor_quality": False,
            "reason": "No image pages supplied for OCR.",
        }

    exe = find_tesseract_binary(tesseract_cmd)
    if not exe:
        return {
            "status": "UNAVAILABLE",
            "available": False,
            "engine": "tesseract",
            "pages_processed": 0,
            "text_excerpt": "",
            "char_count": 0,
            "word_count": 0,
            "mean_confidence": None,
            "poor_quality": False,
            "reason": "OCR extraction unavailable (Tesseract binary not configured).",
        }

    page_results: List[Dict[str, Any]] = []
    texts: List[str] = []
    confs: List[float] = []
    total_words = 0
    failed = 0
    engine_used = "tesseract-cli"

    for idx, img in enumerate(images[:max_images]):
        res = _run_tesseract_cli(exe, img, lang=lang)
        engine_used = str(res.get("engine") or engine_used)
        res["page_index"] = idx + 1
        page_results.append({k: v for k, v in res.items() if k != "text"})
        if res["status"] == "FAILED":
            failed += 1
        if res.get("text"):
            texts.append(res["text"])
            total_words += int(res.get("word_count") or 0)
        if res.get("mean_confidence") is not None:
            confs.append(float(res["mean_confidence"]))

    combined_text = "\n".join(texts).strip()
    mean_conf = round(sum(confs) / len(confs), 2) if confs else None
    if failed == len(images[:max_images]):
        status = "FAILED"
        reason = page_results[0].get("reason") if page_results else "OCR failed on all pages."
        poor = True
    elif not combined_text:
        status = "EMPTY"
        reason = "No readable text detected."
        poor = True
    elif mean_conf is not None and mean_conf < 55.0:
        status = "POOR_QUALITY"
        reason = f"Low OCR confidence ({mean_conf:.1f}%); scan quality may limit text verification."
        poor = True
    else:
        status = "EXTRACTED"
        reason = None
        poor = False

    return {
        "status": status,
        "available": True,
        "engine": engine_used,
        "tesseract_path": exe,
        "pages_processed": len(images[:max_images]),
        "total_images_available": len(images),
        "text_excerpt": combined_text[:800],
        "_full_text": combined_text,
        "char_count": len(combined_text),
        "word_count": total_words,
        "mean_confidence": mean_conf,
        "poor_quality": poor,
        "page_summaries": page_results,
        "reason": reason,
    }
