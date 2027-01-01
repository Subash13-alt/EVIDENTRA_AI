"""Download official pretrained model weights for EVIDENTRA AI safely without duplication."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
MODELS_DIR = BACKEND / "models"


def download_hf_file(repo_id: str, filename: str, local_dir: Path, expected_rel: str | None = None) -> bool:
    rel = expected_rel or filename
    dest = local_dir / rel
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[SKIP] Already exists ({dest.stat().st_size / 1e6:.2f} MB): {dest}")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {repo_id} :: {filename} -> {dest}")
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
        )
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[OK] Verified ({dest.stat().st_size / 1e6:.2f} MB): {dest}")
            return True
        print(f"[FAIL] Downloaded file missing or empty: {dest}")
        return False
    except Exception as exc:
        print(f"[ERROR] Failed downloading {repo_id}/{filename}: {exc}")
        return False


def download_image_ffpp() -> bool:
    cfg = json.loads((MODELS_DIR / "image" / "model_config.json").read_text(encoding="utf-8"))
    print(f"\n--- Image Face Detector: {cfg['model_id']} ---")
    print(f"License: {cfg.get('license')}")
    return download_hf_file(cfg["model_id"], cfg["weights_file"], MODELS_DIR / "image")


def download_imager() -> bool:
    repo = "Imagers/imager-1-pro"
    target = MODELS_DIR / "image_imager"
    print(f"\n--- AI Image Detector: {repo} (ConvNeXt-Base, ~334 MB) ---")
    print("License: Apache 2.0")
    ok = True
    for fn in ["config.json", "preprocessor_config.json", "pytorch_model.bin"]:
        ok = download_hf_file(repo, fn, target) and ok
    # Save local metadata config
    (target / "model_config.json").write_text(
        json.dumps(
            {
                "model_id": repo,
                "version": "1.0",
                "license": "Apache 2.0",
                "label_mapping": {"0": "Real", "1": "AI"},
                "calibrated_threshold": 0.50,
                "threshold_calibrated": False,
                "domain": "AI-generated images (DALL-E 3, Midjourney v6, SDXL, SD3)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ok


def download_smaug() -> bool:
    repo = "abacusai/Smaug-AI-Image-Detector"
    target = MODELS_DIR / "image_smaug"
    print(f"\n--- AI Image Detector: {repo} (EmbeddingGemma-2, ~870 MB) ---")
    print("License: Apache 2.0")
    try:
        from huggingface_hub import snapshot_download

        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo,
            local_dir=str(target),
            ignore_patterns=["*.gguf", "*.md", "assets/*"],
        )
        ok = (target / "model.safetensors").is_file() and (target / "model.safetensors").stat().st_size > 1_000_000
        (target / "model_config.json").write_text(
            json.dumps(
                {
                    "model_id": repo,
                    "version": "2026.1",
                    "license": "Apache 2.0",
                    "calibrated_threshold": 0.50,
                    "threshold_calibrated": False,
                    "domain": "General AI-generated image detection (native-resolution 528x528 crops)",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[{'OK' if ok else 'FAIL'}] Smaug download finished -> {target}")
        return ok
    except Exception as exc:
        print(f"[ERROR] Failed downloading {repo}: {exc}")
        return False


def download_video_ftims() -> bool:
    repo = "FTIMSDeepFake/deepfake-video-detector"
    target = MODELS_DIR / "video_ftims"
    print(f"\n--- Video Face Deepfake Detector: {repo} (~75 MB ONNX) ---")
    print("License: Research / Education only (non-commercial, FaceForensics++ C23)")
    ok = True
    for fn in ["backbone.onnx", "temporal.onnx", "README.md"]:
        ok = download_hf_file(repo, fn, target) and ok
    (target / "model_config.json").write_text(
        json.dumps(
            {
                "model_id": repo,
                "version": "ffpp-c23",
                "license": "Research / Education only (non-commercial, FaceForensics++ C23)",
                "sigmoid_positive_label": "FAKE",
                "calibrated_threshold": 0.50,
                "threshold_calibrated": False,
                "domain": "Facial deepfake video detection (16 aligned 224x224 face crops)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ok


def download_gpttrace() -> bool:
    repo = "nakas/gpttrace-video-v8"
    target = MODELS_DIR / "video_gpttrace"
    print(f"\n--- AI Video Detector: {repo} (frames_fp16w ONNX, ~604 MB) ---")
    print("License: CC BY-SA 4.0")
    ok = True
    for fn in ["config.json", "onnx/frames_fp16w.onnx"]:
        ok = download_hf_file(repo, fn, target) and ok
    return ok


def download_audio_ftims() -> bool:
    cfg = json.loads((MODELS_DIR / "audio" / "model_config.json").read_text(encoding="utf-8"))
    print(f"\n--- Audio Deepfake Detector: {cfg['model_id']} ---")
    print(f"License: {cfg.get('license')}")
    ok = True
    for rel in cfg.get("download_files", []):
        ok = download_hf_file(cfg["model_id"], rel, MODELS_DIR / "audio") and ok
    return ok


def download_openclip() -> bool:
    print("\n--- Source Finder Embeddings: OpenCLIP ViT-B-32 (laion2b_s34b_b79k, ~350 MB) ---")
    print("License: MIT")
    target = MODELS_DIR / "source_clip"
    target.mkdir(parents=True, exist_ok=True)
    return download_hf_file(
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "open_clip_pytorch_model.bin",
        target,
    )


def download_doc_ai_text() -> bool:
    repo = "Hello-SimpleAI/chatgpt-detector-roberta"
    target = MODELS_DIR / "document_ai_text"
    print(f"\n--- Document AI-Text Detector: {repo} (~479 MB) ---")
    print("Domain: AI-generated English text detection (HC3 / ChatGPT vs Human)")
    ok = True
    for fn in [
        "config.json",
        "pytorch_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "README.md",
    ]:
        ok = download_hf_file(repo, fn, target) and ok
    (target / "model_config.json").write_text(
        json.dumps(
            {
                "model_id": repo,
                "version": "roberta-base-hc3",
                "id2label": {"0": "Human", "1": "ChatGPT"},
                "max_tokens": 512,
                "chunk_content_tokens": 450,
                "chunk_overlap_tokens": 50,
                "threshold_calibrated": False,
                "domain": "AI-generated English text detection (trained primarily on ChatGPT/HC3)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained models for EVIDENTRA AI.")
    parser.add_argument("--image", action="store_true", help="EfficientNet-B0 FF++ C23")
    parser.add_argument("--imager", action="store_true", help="Imagers/imager-1-pro (ConvNeXt-Base)")
    parser.add_argument("--smaug", action="store_true", help="abacusai/Smaug-AI-Image-Detector")
    parser.add_argument("--video-ftims", action="store_true", help="FTIMSDeepFake/deepfake-video-detector ONNX")
    parser.add_argument("--gpttrace", action="store_true", help="nakas/gpttrace-video-v8 frames_fp16w ONNX")
    parser.add_argument("--audio", action="store_true", help="FTIMSDeepFake/deepfake-audio-detector ONNX")
    parser.add_argument("--openclip", action="store_true", help="OpenCLIP ViT-B-32 weights")
    parser.add_argument("--doc-ai", action="store_true", help="Hello-SimpleAI/chatgpt-detector-roberta")
    parser.add_argument("--all", action="store_true", help="Download all models")
    args = parser.parse_args()

    any_flag = any(
        [
            args.image,
            args.imager,
            args.smaug,
            args.video_ftims,
            args.gpttrace,
            args.audio,
            args.openclip,
            args.doc_ai,
            args.all,
        ]
    )
    if not any_flag:
        args.all = True

    ok = True
    if args.image or args.all:
        ok = download_image_ffpp() and ok
    if args.imager or args.all:
        ok = download_imager() and ok
    if args.smaug or args.all:
        ok = download_smaug() and ok
    if args.video_ftims or args.all:
        ok = download_video_ftims() and ok
    if args.gpttrace or args.all:
        ok = download_gpttrace() and ok
    if args.audio or args.all:
        ok = download_audio_ftims() and ok
    if args.openclip or args.all:
        ok = download_openclip() and ok
    if args.doc_ai or args.all:
        ok = download_doc_ai_text() and ok

    print("\nNote: Ollama models (qwen3.5:4b, gemma3:latest, nomic-embed-text:latest) are managed via `ollama list` / `ollama pull`.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
