# Troubleshooting

## 1. Agent shows `Model Unavailable`
- Run `python scripts/check_environment.py` to inspect exact missing paths.
- Download weights using `python scripts/download_models.py --all`.
- For audio ONNX, ensure **both** `w2v2.onnx` and `w2v2.onnx.data` exist inside `backend/models/audio/w2v2/`.

## 2. Ollama connection errors
- Start Ollama (`ollama serve`) and confirm `http://127.0.0.1:11434/api/tags` responds.
- Verify `qwen3.5:4b`, `gemma3:latest`, and `nomic-embed-text:latest` via `ollama list`.

## 3. Claim Verification or Source Finder shows `Dataset Missing`
- Claim RAG requires documents in `backend/knowledge_base/documents/` (plus `python scripts/build_knowledge_base.py`).
- Source Finder requires reference images in `backend/datasets/source_images/originals/`.

## 4. `torchvision` operator mismatch on Windows
- Ensure `torch` and `torchvision` come from the same release channel inside `backend\.venv`. Reinstall both together (`pip install --force-reinstall torch torchvision`).

## 5. Audio `.mp3` / `.m4a` or video audio track fails to decode
- Install `ffmpeg` and `ffprobe` on Windows PATH (e.g., `winget install Gyan.FFmpeg`) or set `FFMPEG_PATH` / `FFPROBE_PATH` in `backend\.env`.
