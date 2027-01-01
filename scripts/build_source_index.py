"""Build Source Finder pHash and OpenCLIP ViT-B-32 FAISS indexes (read-only over datasets)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from agents.source_finder_agent.image_indexer import build_clip_faiss_index, build_reference_index
from app.config import get_settings


def main() -> int:
    s = get_settings()
    src_root = s.datasets_dir / "source_images"
    idx_file = src_root / "reference_index.json"
    print(f"Building pHash index across {src_root} (read-only)...")
    entries = build_reference_index(src_root, idx_file)
    collections = sorted({e["collection"] for e in entries})
    print(f"[OK] Indexed {len(entries)} reference images from collections: {collections}")

    print("Building OpenCLIP ViT-B-32 FAISS index...")
    count, err = build_clip_faiss_index(src_root, s)
    if err:
        print(f"[WARN] OpenCLIP FAISS index skipped/failed: {err}")
    else:
        print(f"[OK] Built OpenCLIP FAISS index for {count} images -> {src_root / 'clip_index.faiss'}")
    print(json.dumps({"phash_count": len(entries), "collections": collections, "clip_count": count, "clip_error": err}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
