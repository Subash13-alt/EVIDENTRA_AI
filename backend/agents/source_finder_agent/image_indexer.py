"""Local reference-image indexer for Source Finder Agent.

Scans BOTH:
  - backend/datasets/source_images/originals/
  - backend/datasets/source_images/Coverage/image/  (read-only, supports .tif/.tiff!)
Never modifies, moves, or deletes any dataset files.
Supports both 64-bit pHash and OpenCLIP ViT-B-32 + FAISS vector similarity.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agents.source_finder_agent.hash_utils import compute_phash_hex

logger = logging.getLogger(__name__)
SUPPORTED_REF_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def discover_reference_images(source_images_root: Path) -> List[Tuple[Path, str]]:
    """Discover reference images across originals/ and Coverage/image/ (read-only)."""
    found: List[Tuple[Path, str]] = []
    search_dirs = [
        (source_images_root / "originals", "originals"),
        (source_images_root / "Coverage" / "image", "COVERAGE"),
        (source_images_root / "CoMoFoD", "CoMoFoD"),
    ]
    for folder, collection in search_dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_REF_EXTS:
                found.append((p, collection))
    return found


def build_reference_index(source_images_root: Path, index_file: Path) -> List[Dict[str, Any]]:
    """Scan all reference collections and persist perceptual hashes to reference_index.json."""
    discovered = discover_reference_images(source_images_root)
    entries: List[Dict[str, Any]] = []
    for idx, (path, collection) in enumerate(discovered):
        try:
            phash_hex = compute_phash_hex(path)
            rel = str(path.relative_to(source_images_root)).replace("\\", "/")
            # Flag COVERAGE tampered pairs (e.g. 1t.tif corresponds to original 1.tif)
            is_tampered_pair = collection == "COVERAGE" and path.stem.lower().endswith("t")
            source_pair = f"{path.stem[:-1]}{path.suffix}" if is_tampered_pair else None
            entries.append(
                {
                    "reference_id": f"REF-{idx + 1:04d}",
                    "filename": path.name,
                    "collection": collection,
                    "relative_path": rel,
                    "phash": phash_hex,
                    "is_tampered_variant": is_tampered_pair,
                    "paired_original": source_pair,
                    "indexed_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
                }
            )
        except Exception as exc:
            logger.warning("Skipping unreadable reference image %s: %s", path, exc)

    index_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source_images_root": str(source_images_root),
        "count": len(entries),
        "collections": sorted({e["collection"] for e in entries}),
        "items": entries,
    }
    index_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return entries


def load_or_build_reference_index(source_images_root: Path, index_file: Path) -> List[Dict[str, Any]]:
    """Load reference_index.json or rebuild if reference collections changed."""
    discovered = discover_reference_images(source_images_root)
    current_files = sorted(str(p.relative_to(source_images_root)).replace("\\", "/") for p, _ in discovered)
    if index_file.is_file():
        try:
            data = json.loads(index_file.read_text(encoding="utf-8"))
            items = data.get("items", [])
            indexed_files = sorted(it.get("relative_path", "") for it in items)
            if indexed_files == current_files and len(current_files) > 0:
                return items
            if not current_files and not items:
                return []
        except Exception:
            pass
    return build_reference_index(source_images_root, index_file)


def compute_openclip_embedding(pil_image, settings) -> Optional[np.ndarray]:
    """Compute normalized L2 OpenCLIP ViT-B-32 embedding using lazy ModelManager."""
    from services.model_manager import get_model_manager

    mgr = get_model_manager(settings)
    if not mgr.is_installed("source_openclip"):
        return None

    def _load_clip():
        import open_clip

        device = mgr.resolve_torch_device()
        clip_dir = settings.models_dir / "source_clip"
        weights_file = clip_dir / "open_clip_pytorch_model.bin"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=str(weights_file),
            device=device,
        )
        model.eval()
        return (model, preprocess), device

    try:
        import torch

        (model, preprocess), device = mgr.get_or_load("source_openclip", _load_clip, heavy=True)
        with torch.no_grad():
            img_t = preprocess(pil_image.convert("RGB")).unsqueeze(0).to(device)
            feat = model.encode_image(img_t)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat.detach().cpu().numpy().astype(np.float32)[0]
    except Exception as exc:
        logger.warning("OpenCLIP embedding failed: %s", exc)
        return None


def build_clip_faiss_index(source_images_root: Path, settings) -> Tuple[int, Optional[str]]:
    """Build and persist FAISS cosine-similarity index over local reference images via OpenCLIP."""
    import faiss
    from PIL import Image

    from services.model_manager import get_model_manager

    mgr = get_model_manager(settings)
    if not mgr.is_installed("source_openclip"):
        return 0, "OpenCLIP ViT-B-32 weights not installed. Run scripts/download_models.py --openclip."

    ref_items = load_or_build_reference_index(source_images_root, source_images_root / "reference_index.json")
    if not ref_items:
        return 0, "No local reference images discovered."

    vecs: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    for it in ref_items:
        fp = source_images_root / it["relative_path"]
        if not fp.is_file():
            continue
        try:
            with Image.open(fp) as im:
                emb = compute_openclip_embedding(im, settings)
            if emb is not None:
                vecs.append(emb)
                meta.append(it)
        except Exception as exc:
            logger.warning("Skipping CLIP embedding for %s: %s", fp, exc)

    if not vecs:
        return 0, "Failed to compute any OpenCLIP embeddings."

    mat = np.vstack(vecs).astype(np.float32)
    faiss.normalize_L2(mat)
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)

    faiss_path = source_images_root / "clip_index.faiss"
    meta_path = source_images_root / "clip_meta.json"
    faiss.write_index(index, str(faiss_path))
    meta_path.write_text(json.dumps({"count": len(meta), "dim": int(mat.shape[1]), "items": meta}, indent=2), encoding="utf-8")
    return len(meta), None


def search_clip_faiss(pil_image, source_images_root: Path, settings, top_k: int = 5) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query persisted OpenCLIP FAISS index for visually similar reference images."""
    faiss_path = source_images_root / "clip_index.faiss"
    meta_path = source_images_root / "clip_meta.json"
    if not faiss_path.is_file() or not meta_path.is_file():
        return [], "OpenCLIP FAISS index not built yet (run scripts/build_source_index.py)."

    import faiss

    emb = compute_openclip_embedding(pil_image, settings)
    if emb is None:
        return [], "OpenCLIP ViT-B-32 model unavailable."

    index = faiss.read_index(str(faiss_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8")).get("items", [])
    q = emb.reshape(1, -1).astype(np.float32)
    faiss.normalize_L2(q)
    scores, idxs = index.search(q, min(top_k, len(meta)))
    hits: List[Dict[str, Any]] = []
    for sc, i in zip(scores[0], idxs[0]):
        if i < 0 or i >= len(meta):
            continue
        it = meta[i]
        hits.append(
            {
                "reference_id": it["reference_id"],
                "filename": it["filename"],
                "collection": it.get("collection", "local"),
                "relative_path": it["relative_path"],
                "clip_cosine_similarity": round(float(sc), 4),
                "is_tampered_variant": bool(it.get("is_tampered_variant", False)),
                "paired_original": it.get("paired_original"),
            }
        )
    return hits, None
