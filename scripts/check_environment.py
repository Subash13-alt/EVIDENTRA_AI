"""Verify Python, GPU/VRAM, Ollama, pretrained models, and system tools for EVIDENTRA AI."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from services.model_health import check_dataset_readiness, check_local_models
from services.model_loader import detect_compute_environment


def main() -> int:
    print("=== EVIDENTRA AI Environment Check ===")
    print(f"Python: {sys.version.split()[0]}")
    compute = detect_compute_environment()
    print(f"CUDA available: {compute['cuda_available']} | Device: {compute['device']} | GPU: {compute['gpu_name']} | VRAM GB: {compute['vram_gb']}")
    print(f"ONNX providers: {compute['onnx_providers']}")

    for tool in ("ffmpeg", "ffprobe", "exiftool", "ollama", "node", "npm"):
        print(f"Tool {tool:10s}: {shutil.which(tool) or 'NOT FOUND'}")

    health = check_local_models()
    ollama = health["ollama"]
    print(f"\nOllama running : {ollama['running']} ({ollama.get('base_url')})")
    if ollama["running"]:
        print(f"Ollama models  : {ollama['installed_models']}")
        print(f"Configured OK  : {ollama['availability']}")
    else:
        print(f"Ollama notice  : {ollama.get('error')}")

    print(f"\nImage model    : {health['image_detector']['status']} -> {health['image_detector']['path']}")
    print(f"Audio ONNX     : {health['audio_detector']['status']} -> {health['audio_detector']['onnx_path']}")

    ds = check_dataset_readiness()
    print("\n=== Dataset Readiness ===")
    for k, v in ds.items():
        print(f"  {k:15s}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
