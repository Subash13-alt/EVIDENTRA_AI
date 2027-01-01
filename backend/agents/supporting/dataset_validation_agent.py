"""Agent 8 – Dataset Validation Agent (read-only).

Strictly NEVER modifies, moves, deletes, or overwrites any dataset directory or file.
Inspects all attached datasets, checks integrity, labels, duplicates, class imbalance,
possible leakage, and outputs a complete dataset manifest JSON.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings, get_settings


def _sha256_quick(path: Path, max_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(max_bytes))
    h.update(str(path.stat().st_size).encode("utf-8"))
    return h.hexdigest()


class DatasetValidationAgent:
    """Agent 8: Read-only dataset inventory, integrity, duplicate, and imbalance validator."""

    agent_id = "dataset_validation"
    agent_name = "Dataset Validation Agent"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def _scan_dir(
        self,
        folder: Path,
        valid_exts: Tuple[str, ...],
        sample_integrity_limit: int = 50,
    ) -> Dict[str, Any]:
        if not folder.exists():
            return {"exists": False, "file_count": 0, "size_mb": 0.0, "corrupt_samples": [], "duplicate_count": 0}
        files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in valid_exts]
        total_bytes = sum(p.stat().st_size for p in files)
        corrupt: List[str] = []
        seen_hashes: Dict[str, str] = {}
        duplicates: List[Tuple[str, str]] = []

        step = max(1, len(files) // max(1, sample_integrity_limit)) if files else 1
        sampled = files[::step][:sample_integrity_limit]
        for p in sampled:
            try:
                sz = p.stat().st_size
                if sz == 0:
                    corrupt.append(str(p.relative_to(folder)))
                    continue
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
                    from PIL import Image

                    with Image.open(p) as im:
                        im.verify()
                elif p.suffix.lower() == ".json":
                    json.loads(p.read_text(encoding="utf-8", errors="replace"))
                elif p.suffix.lower() == ".wav":
                    with p.open("rb") as f:
                        hdr = f.read(12)
                    if not (hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"):
                        corrupt.append(str(p.relative_to(folder)))
                elif p.suffix.lower() == ".mp4":
                    with p.open("rb") as f:
                        hdr = f.read(12)
                    if len(hdr) < 8 or hdr[4:8] not in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}:
                        corrupt.append(str(p.relative_to(folder)))
                qh = _sha256_quick(p)
                if qh in seen_hashes:
                    duplicates.append((seen_hashes[qh], str(p.relative_to(folder))))
                else:
                    seen_hashes[qh] = str(p.relative_to(folder))
            except Exception:
                corrupt.append(str(p.relative_to(folder)))

        return {
            "exists": True,
            "file_count": len(files),
            "size_mb": round(total_bytes / (1024 * 1024), 2),
            "integrity_checked_sample": len(sampled),
            "corrupt_samples": corrupt[:10],
            "corrupt_count_in_sample": len(corrupt),
            "duplicate_count_in_sample": len(duplicates),
            "duplicate_samples": duplicates[:5],
        }

    def run_validation(self, save_manifest: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ds = self.settings.datasets_dir
        kb = self.settings.knowledge_base_dir

        img_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
        vid_exts = (".mp4", ".mov", ".avi", ".mkv")
        aud_exts = (".wav", ".flac", ".mp3", ".ogg", ".m4a")

        img_real = self._scan_dir(ds / "image" / "real", img_exts)
        img_fake = self._scan_dir(ds / "image" / "fake", img_exts)
        vid_real = self._scan_dir(ds / "video" / "real", vid_exts)
        vid_fake = self._scan_dir(ds / "video" / "fake", vid_exts)
        aud_real = self._scan_dir(ds / "audio" / "real", aud_exts)
        aud_fake = self._scan_dir(ds / "audio" / "fake", aud_exts)
        claims_scan = self._scan_dir(ds / "claims", (".csv", ".tsv", ".json", ".jsonl", ".xlsx"))
        claims_img_scan = self._scan_dir(ds / "claims", (".png", ".jpg", ".jpeg"))
        meta_scan = self._scan_dir(ds / "metadata", (".jpg", ".jpeg", ".png", ".mp4", ".pdf", ".json"))
        cov_scan = self._scan_dir(ds / "source_images" / "Coverage" / "image", img_exts)
        orig_scan = self._scan_dir(ds / "source_images" / "originals", img_exts)
        kb_scan = self._scan_dir(kb / "documents", (".txt", ".md", ".csv", ".json", ".jsonl", ".pdf", ".docx"))

        def imbalance_note(n_real: int, n_fake: int) -> Dict[str, Any]:
            tot = n_real + n_fake
            if tot == 0:
                return {"ratio_real": None, "balanced": False, "warning": "Empty dataset"}
            ratio = n_real / tot
            return {
                "ratio_real": round(ratio, 3),
                "balanced": 0.35 <= ratio <= 0.65,
                "warning": None if 0.35 <= ratio <= 0.65 else f"Class imbalance detected (real={n_real}, fake={n_fake})",
            }

        # Check filename overlap leakage between real & fake
        def check_leakage(a: Path, b: Path, exts: Tuple[str, ...]) -> int:
            if not a.exists() or not b.exists():
                return 0
            sa = {p.name.lower() for p in a.rglob("*") if p.is_file() and p.suffix.lower() in exts}
            sb = {p.name.lower() for p in b.rglob("*") if p.is_file() and p.suffix.lower() in exts}
            return len(sa & sb)

        datasets_manifest = [
            {
                "name": "Image Forensics Dataset (real/fake)",
                "agent": "image",
                "actual_path": str(ds / "image"),
                "file_count": img_real["file_count"] + img_fake["file_count"],
                "size_mb": round(img_real["size_mb"] + img_fake["size_mb"], 2),
                "labels": {"real": img_real["file_count"], "fake": img_fake["file_count"]},
                "class_balance": imbalance_note(img_real["file_count"], img_fake["file_count"]),
                "possible_leakage_filename_overlap": check_leakage(ds / "image" / "real", ds / "image" / "fake", img_exts),
                "source_url": "User-supplied local dataset",
                "license": "Check original dataset terms (academic demo)",
                "validation_status": "READY" if (img_real["file_count"] + img_fake["file_count"]) > 0 else "EMPTY",
                "integration_status": "INTEGRATED (evaluation + calibration)",
                "corrupt_samples": img_real["corrupt_samples"] + img_fake["corrupt_samples"],
                "duplicates_in_sample": img_real["duplicate_count_in_sample"] + img_fake["duplicate_count_in_sample"],
            },
            {
                "name": "SDFVD2.0 Small Scale Deepfake Video Dataset",
                "agent": "video",
                "actual_path": str(ds / "video"),
                "file_count": vid_real["file_count"] + vid_fake["file_count"],
                "size_mb": round(vid_real["size_mb"] + vid_fake["size_mb"], 2),
                "labels": {"real": vid_real["file_count"], "fake": vid_fake["file_count"]},
                "class_balance": imbalance_note(vid_real["file_count"], vid_fake["file_count"]),
                "possible_leakage_filename_overlap": check_leakage(ds / "video" / "real", ds / "video" / "fake", vid_exts),
                "source_url": "SDFVD2.0",
                "license": "Academic / Research use",
                "validation_status": "READY" if (vid_real["file_count"] + vid_fake["file_count"]) > 0 else "EMPTY",
                "integration_status": "INTEGRATED (evaluation + calibration)",
                "corrupt_samples": vid_real["corrupt_samples"] + vid_fake["corrupt_samples"],
                "duplicates_in_sample": vid_real["duplicate_count_in_sample"] + vid_fake["duplicate_count_in_sample"],
            },
            {
                "name": "MLAAD-tiny Audio Deepfake Dataset (EN/DE)",
                "agent": "audio",
                "actual_path": str(ds / "audio"),
                "file_count": aud_real["file_count"] + aud_fake["file_count"],
                "size_mb": round(aud_real["size_mb"] + aud_fake["size_mb"], 2),
                "labels": {"real": aud_real["file_count"], "fake": aud_fake["file_count"]},
                "class_balance": imbalance_note(aud_real["file_count"], aud_fake["file_count"]),
                "possible_leakage_filename_overlap": check_leakage(ds / "audio" / "real", ds / "audio" / "fake", aud_exts),
                "source_url": "https://deepfake-total.com/mlaad",
                "license": "Academic / Research use",
                "validation_status": "READY" if (aud_real["file_count"] + aud_fake["file_count"]) > 0 else "EMPTY",
                "integration_status": "INTEGRATED (evaluation + calibration)",
                "corrupt_samples": aud_real["corrupt_samples"] + aud_fake["corrupt_samples"],
                "duplicates_in_sample": aud_real["duplicate_count_in_sample"] + aud_fake["duplicate_count_in_sample"],
            },
            {
                "name": "Claim RAG / Fake News / Multilingual News Datasets",
                "agent": "claim",
                "actual_path": str(ds / "claims"),
                "file_count": claims_scan["file_count"] + claims_img_scan["file_count"],
                "size_mb": round(claims_scan["size_mb"] + claims_img_scan["size_mb"], 2),
                "labels": {"structured_text_files": claims_scan["file_count"], "image_files": claims_img_scan["file_count"]},
                "source_url": "Local preserved collections (ISOT, Fake or Real News, Fake News Detection, Multilingual News)",
                "license": "See individual dataset READMEs (academic demo)",
                "validation_status": "READY" if claims_scan["file_count"] > 0 else "EMPTY",
                "integration_status": "PRESERVED_READ_ONLY (SciFact corpus optional; FEVER 8GB dump excluded)",
                "missing_files": ["SciFact corpus (not present in claims/)"],
                "corrupt_samples": claims_scan["corrupt_samples"],
            },
            {
                "name": "C2PA Public Test Files",
                "agent": "metadata",
                "actual_path": str(ds / "metadata" / "public-testfiles-main"),
                "file_count": meta_scan["file_count"],
                "size_mb": meta_scan["size_mb"],
                "labels": {"test_media_and_manifests": meta_scan["file_count"]},
                "source_url": "https://github.com/c2pa-org/public-testfiles",
                "license": "MIT / CC-BY (C2PA public test suite)",
                "validation_status": "READY" if meta_scan["file_count"] > 0 else "EMPTY",
                "integration_status": "INTEGRATED (c2pa-python verification testing)",
                "corrupt_samples": meta_scan["corrupt_samples"],
            },
            {
                "name": "COVERAGE Copy-Move Forgery Database",
                "agent": "source",
                "actual_path": str(ds / "source_images" / "Coverage"),
                "file_count": cov_scan["file_count"],
                "size_mb": cov_scan["size_mb"],
                "labels": {"images_tif": cov_scan["file_count"], "originals_dir_extras": orig_scan["file_count"]},
                "source_url": "https://github.com/wenbihan/coverage",
                "license": "Academic / Research use (cite Wen et al., ICIP 2016)",
                "validation_status": "READY" if (cov_scan["file_count"] + orig_scan["file_count"]) > 0 else "EMPTY",
                "integration_status": "INTEGRATED (pHash + OpenCLIP FAISS reference index)",
                "corrupt_samples": cov_scan["corrupt_samples"],
            },
            {
                "name": "Backend Knowledge Base (documents & indexes)",
                "agent": "claim",
                "actual_path": str(kb),
                "file_count": kb_scan["file_count"],
                "size_mb": kb_scan["size_mb"],
                "labels": {"faiss_ready": (kb / "faiss_index" / "index.faiss").is_file(), "bm25_ready": (kb / "bm25_index" / "bm25.pkl").is_file()},
                "source_url": "Local application index (separate from datasets/claims/)",
                "license": "Derived from attached local reference documents",
                "validation_status": "READY" if ((kb / "faiss_index" / "index.faiss").is_file() or (kb / "bm25_index" / "bm25.pkl").is_file()) else "EMPTY",
                "integration_status": "OPERATIONAL" if (kb / "bm25_index" / "bm25.pkl").is_file() else "NEEDS_INGESTION",
            },
        ]

        report = {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "processing_time_sec": round(time.perf_counter() - t0, 3),
            "read_only_guarantee": "No files inside backend/datasets/ were modified, moved, renamed, or deleted.",
            "datasets": datasets_manifest,
        }
        if save_manifest:
            out = self.settings.reports_dir / "dataset_manifest.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
