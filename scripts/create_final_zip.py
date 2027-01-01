"""Create clean distributable ZIP archive: EVIDENTRA_AI_FINAL_COMPLETE.zip

Excludes:
  - .venv, node_modules, __pycache__, .pytest_cache, .git, dist
  - Large downloaded model weights (backend/models/*/*.bin, *.pth, *.onnx, *.onnx.data, *.safetensors, .cache)
  - Large datasets (backend/datasets/* media/csv/xlsx/tif files; keeps READMEs & configs)
  - User-uploaded evidence & generated reports/PDFs/artifacts
  - Generated binary indexes (faiss/bm25)
Includes:
  - All source code (backend, frontend, scripts)
  - Model & dataset config JSONs, READMEs, docs (incl. MODEL_MANIFEST.json & EVALUATION_REPORT.md)
  - Windows PowerShell scripts, requirements.txt, package.json, .env.example
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "EVIDENTRA_AI_FINAL_COMPLETE.zip"

EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".cache",
    "dist",
    "uploads",
    "temporary",
}

EXCLUDE_EXTS = {
    ".pyc",
    ".pyo",
    ".pth",
    ".pt",
    ".bin",
    ".onnx",
    ".data",
    ".safetensors",
    ".gguf",
    ".ckpt",
    ".faiss",
    ".pkl",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pdf",
    ".wav",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".tif",
    ".tiff",
    ".mat",
    ".csv",
    ".xlsx",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".ttf",
    ".backup",
    ".bak",
    ".swp",
    ".zip",
}


def should_include(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    parts = set(rel.parts)
    if parts & EXCLUDE_DIRS:
        return False
    if path.name == ".env":
        return False
    # Exclude generated per-investigation JSON reports
    if "reports" in rel.parts and "json" in rel.parts and path.suffix.lower() == ".json":
        return False
    # Keep dataset_manifest.json and model_evaluation.json
    if path.name in {"dataset_manifest.json", "model_evaluation.json"}:
        return True
    # Exclude downloaded HuggingFace model repo files inside backend/models/, keeping README & model_config.json
    if "models" in rel.parts:
        return path.name.lower() in {"readme.md", "model_config.json"}
    # Exclude large dataset directories except README.md and small *.json configs
    if "datasets" in rel.parts:
        return path.name.lower() in {"readme.md", "dataset_config.json", "sample_metadata.json"}
    # Exclude knowledge_base generated artifacts except README.md, kb_manifest.json, and built-in documents/*.md|.txt
    if "knowledge_base" in rel.parts:
        if "documents" in rel.parts and path.suffix.lower() in {".md", ".txt"}:
            return True
        return path.name.lower() in {"readme.md", "kb_manifest.json"}
    if path.suffix.lower() in EXCLUDE_EXTS:
        return False
    return True


def main() -> int:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        dp = Path(dirpath)
        for fn in filenames:
            p = dp / fn
            if should_include(p):
                files.append(p)
    files.sort()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            arcname = f"EVIDENTRA_AI_FINAL_COMPLETE/{p.relative_to(ROOT).as_posix()}"
            zf.write(p, arcname=arcname)
    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"[OK] Created {OUT_ZIP} ({size_mb:.2f} MB, {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
