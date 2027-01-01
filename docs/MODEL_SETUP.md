# Model Setup Guide

Large pretrained weights are **not** bundled inside the ZIP. You can launch the application immediately (missing models report `Model Unavailable`), or download them using the provided script.

## 1. Hugging Face Pretrained Detectors

Run:

```powershell
python scripts/download_models.py --all
```

This downloads (skipping files already present):
1. **Image Detector (`Xicor9/efficientnet-b0-ffpp-c23`)**
   - Target: `backend/models/image/efficientnet_b0_ffpp_c23.pth`
   - Intended use: Academic/research detection of manipulated faces (FaceForensics++ C23).
2. **Audio Detector (`FTIMSDeepFake/deepfake-audio-detector`)**
   - Targets: `backend/models/audio/w2v2/w2v2.onnx` and `backend/models/audio/w2v2/w2v2.onnx.data`
   - Input: `16,000 Hz` mono waveform (`input_values`, float32); output `logits` (`0 -> REAL`, `1 -> FAKE`).
   - Intended use: Non-commercial research/education (ASVspoof 2019 LA).

## 2. Local Ollama Models

Ensure Ollama is running (`ollama serve`) and verify models:

```powershell
ollama list
```

Expected models configured in `backend/.env`:
- `qwen3.5:4b` (Lead Agent synthesis & Claim RAG reasoning)
- `gemma3:latest` (Optional secondary analysis)
- `nomic-embed-text:latest` (Knowledge-base dense embeddings for FAISS)

If a model is missing, pull it with `ollama pull <model_name>`.
