"""Content & claim-candidate extraction from documents, images, videos, and audio.

Reuses ONLY locally available tools/libraries:
- PDF selectable text via pypdf (+ Tesseract OCR fallback when scanned).
- DOCX text via python-docx (paragraphs + tables).
- Image/video keyframe OCR via existing Tesseract OCR wrapper (gracefully unavailable if missing).
- Audio/video speech-to-text via locally installed faster-whisper or openai-whisper (gracefully unavailable if missing; never downloads weights).

Never fabricates transcripts or OCR text.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from PIL import Image

from agents.document_agent.ocr_analyzer import find_tesseract_binary, run_ocr_on_images
from app.schemas import MediaModality

logger = logging.getLogger(__name__)

MAX_EXTRACTED_CHARS = 12000


def _transcribe_with_local_stt(media_path: Path, ffmpeg_path: str = "") -> Dict[str, Any]:
    """Run speech-to-text ONLY if faster-whisper or whisper is already installed locally."""
    # Prefer faster-whisper (CPU int8 friendly for 16 GB RAM / 6 GB VRAM)
    try:
        from faster_whisper import WhisperModel  # type: ignore

        try:
            model = WhisperModel("tiny", device="cpu", compute_type="int8", local_files_only=True)
            segments, info = model.transcribe(str(media_path), vad_filter=True)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            del model
            return {
                "status": "EXTRACTED" if text else "EMPTY",
                "engine": "faster-whisper (local tiny)",
                "text": text[:MAX_EXTRACTED_CHARS],
                "language": getattr(info, "language", None),
                "reason": None if text else "Speech-to-text completed but detected no spoken words.",
            }
        except Exception as exc:
            return {
                "status": "UNAVAILABLE",
                "engine": "faster-whisper",
                "text": "",
                "reason": f"faster-whisper installed, but no local cached model weights available ({exc}).",
            }
    except ImportError:
        pass

    # Fallback: openai-whisper only if model cache already exists locally
    try:
        import whisper  # type: ignore

        cache_dir = Path.home() / ".cache" / "whisper"
        cached_pts = sorted(cache_dir.glob("*.pt")) if cache_dir.exists() else []
        if not cached_pts:
            return {
                "status": "UNAVAILABLE",
                "engine": "whisper",
                "text": "",
                "reason": "openai-whisper is installed, but no cached local model weights were found (no download performed).",
            }
        model_name = cached_pts[0].stem
        model = whisper.load_model(model_name, device="cpu", download_root=str(cache_dir))
        result = model.transcribe(str(media_path), fp16=False)
        text = str(result.get("text") or "").strip()
        del model
        return {
            "status": "EXTRACTED" if text else "EMPTY",
            "engine": f"whisper ({model_name})",
            "text": text[:MAX_EXTRACTED_CHARS],
            "language": result.get("language"),
            "reason": None if text else "Speech-to-text completed but detected no spoken words.",
        }
    except ImportError:
        pass
    except Exception as exc:
        return {
            "status": "FAILED",
            "engine": "whisper",
            "text": "",
            "reason": f"Local speech-to-text failed: {exc}",
        }

    return {
        "status": "UNAVAILABLE",
        "engine": "speech-to-text",
        "text": "",
        "reason": "Speech-to-text unavailable; supply a manual claim to verify spoken statements.",
    }


def _extract_pdf_text_and_images(path: Path) -> tuple[str, List[Image.Image], List[str]]:
    notes: List[str] = []
    texts: List[str] = []
    images: List[Image.Image] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        for page in reader.pages[:20]:
            try:
                t = (page.extract_text() or "").strip()
                if t:
                    texts.append(t)
            except Exception:
                continue
            if len(images) < 5:
                try:
                    for img_obj in getattr(page, "images", []):
                        if len(images) >= 5:
                            break
                        from io import BytesIO

                        with Image.open(BytesIO(img_obj.data)) as im:
                            images.append(im.convert("RGB").copy())
                except Exception:
                    continue
        joined = "\n".join(texts).strip()
        if joined:
            notes.append(f"Extracted {len(joined)} character(s) of selectable text from PDF ({len(reader.pages)} page(s)).")
        return joined[:MAX_EXTRACTED_CHARS], images, notes
    except Exception as exc:
        notes.append(f"PDF text extraction failed: {exc}")
        return "", [], notes


def _extract_docx_text(path: Path) -> tuple[str, List[str]]:
    notes: List[str] = []
    parts: List[str] = []
    try:
        from docx import Document

        doc = Document(str(path))
        for p in doc.paragraphs:
            t = p.text.strip()
            if t:
                parts.append(t)
        for tbl in doc.tables[:20]:
            for row in tbl.rows[:50]:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        joined = "\n".join(parts).strip()
        if joined:
            notes.append(f"Extracted {len(joined)} character(s) from DOCX paragraphs and tables.")
        return joined[:MAX_EXTRACTED_CHARS], notes
    except Exception as exc:
        notes.append(f"DOCX text extraction failed: {exc}")
        return "", notes


def _sample_video_keyframes(video_path: Path, max_frames: int = 3) -> List[Image.Image]:
    frames: List[Image.Image] = []
    try:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            ok, fr = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        else:
            indices = sorted({int(total * r) for r in (0.2, 0.5, 0.8)})[:max_frames]
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, idx)))
                ok, fr = cap.read()
                if ok:
                    frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()
    except Exception as exc:
        logger.debug("Video keyframe sampling for OCR failed: %s", exc)
    return frames


def extract_claim_text_from_media(
    file_path: Optional[Path],
    modality: MediaModality,
    ffmpeg_path: str = "",
    tesseract_cmd: str = "",
) -> Dict[str, Any]:
    """Extract factual claim-candidate text from an uploaded file using local tools only."""
    sources_checked: List[str] = []
    unavailable_checks: List[str] = []
    notes: List[str] = []
    collected: List[str] = []
    source_labels: List[str] = []

    if file_path is None or not file_path.is_file():
        return {
            "text": "",
            "source": "none",
            "sources_checked": sources_checked,
            "unavailable_checks": unavailable_checks,
            "notes": ["No uploaded file available for text extraction."],
        }

    ext = file_path.suffix.lower()

    if modality == MediaModality.DOCUMENT:
        if ext == ".pdf":
            sources_checked.append("pypdf_text")
            pdf_text, pdf_imgs, pdf_notes = _extract_pdf_text_and_images(file_path)
            notes.extend(pdf_notes)
            if pdf_text:
                collected.append(pdf_text)
                source_labels.append("document_pdf_text")
            elif pdf_imgs:
                sources_checked.append("tesseract_ocr")
                ocr_res = run_ocr_on_images(pdf_imgs, max_images=3, tesseract_cmd=tesseract_cmd)
                if ocr_res.get("status") == "EXTRACTED" and ocr_res.get("_full_text"):
                    collected.append(str(ocr_res["_full_text"])[:MAX_EXTRACTED_CHARS])
                    source_labels.append("document_ocr")
                    notes.append(f"OCR extracted {ocr_res.get('word_count', 0)} word(s) from scanned PDF.")
                elif ocr_res.get("status") == "UNAVAILABLE":
                    unavailable_checks.append(str(ocr_res.get("reason") or "Tesseract OCR unavailable."))
                else:
                    notes.append(f"OCR status on scanned PDF: {ocr_res.get('status')} — {ocr_res.get('reason') or ''}".strip())
        elif ext == ".docx":
            sources_checked.append("python_docx_text")
            docx_text, docx_notes = _extract_docx_text(file_path)
            notes.extend(docx_notes)
            if docx_text:
                collected.append(docx_text)
                source_labels.append("document_docx_text")
        else:
            sources_checked.append("tesseract_ocr")
            try:
                with Image.open(file_path) as im:
                    ocr_res = run_ocr_on_images([im.convert("RGB").copy()], max_images=1, tesseract_cmd=tesseract_cmd)
                if ocr_res.get("status") == "EXTRACTED" and ocr_res.get("_full_text"):
                    collected.append(str(ocr_res["_full_text"])[:MAX_EXTRACTED_CHARS])
                    source_labels.append("document_image_ocr")
                    notes.append(f"OCR extracted {ocr_res.get('word_count', 0)} word(s) from document image.")
                elif ocr_res.get("status") == "UNAVAILABLE":
                    unavailable_checks.append(str(ocr_res.get("reason") or "Tesseract OCR unavailable."))
                else:
                    notes.append(f"OCR status on document image: {ocr_res.get('status')}.")
            except Exception as exc:
                notes.append(f"Could not open document image for OCR: {exc}")

    elif modality == MediaModality.IMAGE:
        sources_checked.append("tesseract_ocr")
        try:
            with Image.open(file_path) as im:
                ocr_res = run_ocr_on_images([im.convert("RGB").copy()], max_images=1, tesseract_cmd=tesseract_cmd)
            if ocr_res.get("status") == "EXTRACTED" and ocr_res.get("_full_text"):
                collected.append(str(ocr_res["_full_text"])[:MAX_EXTRACTED_CHARS])
                source_labels.append("image_ocr")
                notes.append(f"OCR extracted {ocr_res.get('word_count', 0)} word(s) from uploaded image.")
            elif ocr_res.get("status") == "UNAVAILABLE":
                unavailable_checks.append(str(ocr_res.get("reason") or "Tesseract OCR unavailable."))
            else:
                notes.append(f"OCR ran on image with status {ocr_res.get('status')}: {ocr_res.get('reason') or 'No readable text.'}")
        except Exception as exc:
            notes.append(f"Could not open image for OCR: {exc}")

    elif modality == MediaModality.AUDIO:
        sources_checked.append("speech_to_text")
        stt = _transcribe_with_local_stt(file_path, ffmpeg_path=ffmpeg_path)
        if stt["status"] == "EXTRACTED" and stt["text"]:
            collected.append(stt["text"])
            source_labels.append(f"audio_stt:{stt['engine']}")
            notes.append(f"Transcribed {len(stt['text'].split())} word(s) from audio using {stt['engine']}.")
        elif stt["status"] == "UNAVAILABLE":
            unavailable_checks.append(stt["reason"])
        else:
            notes.append(str(stt.get("reason") or f"Speech-to-text status: {stt['status']}"))

    elif modality == MediaModality.VIDEO:
        # 1) Speech-to-text on video soundtrack (if local engine exists)
        sources_checked.append("speech_to_text")
        stt = _transcribe_with_local_stt(file_path, ffmpeg_path=ffmpeg_path)
        if stt["status"] == "EXTRACTED" and stt["text"]:
            collected.append(stt["text"])
            source_labels.append(f"video_stt:{stt['engine']}")
            notes.append(f"Transcribed {len(stt['text'].split())} word(s) from video audio using {stt['engine']}.")
        elif stt["status"] == "UNAVAILABLE":
            unavailable_checks.append(stt["reason"])
        else:
            notes.append(str(stt.get("reason") or f"Speech-to-text status: {stt['status']}"))

        # 2) On-screen text OCR on up to 3 keyframes (if Tesseract exists)
        sources_checked.append("video_keyframe_ocr")
        if find_tesseract_binary(tesseract_cmd) is None:
            unavailable_checks.append(
                "On-screen video caption OCR unavailable."
            )
        else:
            kframes = _sample_video_keyframes(file_path, max_frames=3)
            if kframes:
                ocr_res = run_ocr_on_images(kframes, max_images=3, tesseract_cmd=tesseract_cmd)
                if ocr_res.get("status") == "EXTRACTED" and ocr_res.get("_full_text"):
                    collected.append(str(ocr_res["_full_text"])[:MAX_EXTRACTED_CHARS])
                    source_labels.append("video_keyframe_ocr")
                    notes.append(f"OCR extracted {ocr_res.get('word_count', 0)} word(s) from {len(kframes)} sampled video frame(s).")
                else:
                    notes.append(f"Video keyframe OCR status: {ocr_res.get('status')}.")

    combined = "\n".join(c.strip() for c in collected if c.strip()).strip()[:MAX_EXTRACTED_CHARS]
    return {
        "text": combined,
        "source": "+".join(source_labels) if source_labels else "none",
        "sources_checked": sources_checked,
        "unavailable_checks": unavailable_checks,
        "notes": notes,
    }
