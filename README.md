# EVIDENTRA AI — Complete Multi-Agent Digital Forensics System

Academic/hackathon digital forensic investigation platform built by **Team NEXOVATORS** with a preserved **React 19 + Vite + Tailwind CSS 4** frontend and a **FastAPI + LangGraph + Ollama** Python 3.11 backend designed for Windows 11 (16 GB RAM, 6 GB VRAM RTX 3050, ₹0 cloud budget).

## Proposed Architecture: 14 Agents (7 Core + 7 Supporting)

### 7 Core Agents
1. **Agent 1 — Image Detection Agent** (`backend/agents/image_agent/`): Independent evaluation of **Imagers/imager-1-pro** (AI-generated, ConvNeXt-Base, Apache 2.0), **abacusai/Smaug-AI-Image-Detector** (AI-generated, EmbeddingGemma-2, Apache 2.0), and **Xicor9/efficientnet-b0-ffpp-c23** (face manipulation only, FF++ C23). Never blindly averages distinct tasks.
2. **Agent 2 — Video Detection Agent** (`backend/agents/video_agent/`): Separate evaluation of **FTIMSDeepFake/deepfake-video-detector** (EfficientNet-B4 + Bi-LSTM w/ attention ONNX, face deepfake) and **nakas/gpttrace-video-v8** (`frames_fp16w` ONNX, PE-Core-L/14, CC BY-SA 4.0, AI-generated video), plus adaptive frame sampling, progress callbacks, and screen-recording awareness.
3. **Agent 3 — Audio Detection Agent** (`backend/agents/audio_agent/`): **FTIMSDeepFake/deepfake-audio-detector** (Wav2Vec2-XLS-R ONNX, ASVspoof 2019 LA) with chunked inference, clipping/noise-floor checks, and calibrated false-positive protection.
4. **Agent 4 — Claim RAG Agent** (`backend/agents/claim_rag_agent/`): Extracts individual atomic claims, runs hybrid **BM25 + FAISS (`nomic-embed-text:latest`)** retrieval, reasons via local Ollama **`qwen3.5:4b`**, verifies every cited `doc_id` (rejecting fabricated citations), and returns `SUPPORTS`, `REFUTES`, or `NOT ENOUGH EVIDENCE`.
5. **Agent 5 — Metadata Analysis Agent** (`backend/agents/metadata_agent/`): Deterministic SHA-256, ExifTool (with Pillow/Mutagen/FFprobe fallback), and **`c2pa-python`** cryptographic verification distinguishing `VALID`, `INVALID`, `MISSING`, `MARKER_DETECTED_UNVERIFIED`, and `UNAVAILABLE`.
6. **Agent 6 — Source Finder Agent** (`backend/agents/source_finder_agent/`): Local 64-bit **pHash** + **OpenCLIP ViT-B-32 + FAISS** visual similarity over `originals/`, `Coverage/image/` (`.tif`), and `CoMoFoD/`. Explicitly never claims open-internet search.
7. **Agent 7 — Lead Investigation Agent** (`backend/lead_agent/`): LangGraph `StateGraph` orchestrating routing, sequential GPU-safe execution, conflict detection, Stage 2 cross-modal check, deterministic fusion, and conservative verdicts (`Likely Authentic`, `Suspicious`, `Inconclusive`).

### 7 Supporting Agents (`backend/agents/supporting/`)
8. **Dataset Validation Agent** — Read-only integrity, duplicate, imbalance, and leakage checks; writes `backend/reports/dataset_manifest.json`.
9. **Model Validation & Calibration Agent** — Real precision/recall/F1/confusion-matrix/FPR/FNR evaluation harness; writes `backend/reports/model_evaluation.json`.
10. **Anomaly Detection Agent** — Flags compression, transcoding, screen-recording, audio noise/clipping, and cross-agent discrepancies without treating anomalies as proof of fakery.
11. **Evidence Verification Agent** — Rejects fabricated citations, catches mislabeled uncalibrated scores, enforces metadata/error honesty, and validates the Lead report.
12. **Knowledge Base Management Agent** — Keeps `backend/knowledge_base/` separate from `backend/datasets/claims/`, deduplicates, chunks, embeds via Ollama `nomic-embed-text`, and builds BM25 + FAISS indexes.
13. **Media Preprocessing & Quality Agent** — Magic-byte validation, corruption detection, resolution/FPS/duration/sharpness/sample-rate checks.
14. **Evidence Integrity & Audit Agent** — SHA-256 file preservation checks, model provenance tracking, and tamper-evident hash-chained SQLite audit history.

## Lazy Model Management (6 GB VRAM / 16 GB RAM)
- `backend/services/model_manager.py` never loads weights at FastAPI startup.
- Enforces sequential heavy-model loading, automatic unloading before loading the next model (and before Ollama Lead synthesis), RAM/VRAM checks via `psutil` + `torch.cuda`/`nvidia-smi`, CPU fallback, and live Ollama `/api/ps` tracking.
- `GET /models/status` reports `installed` vs `loaded` vs `loading` vs `error` separately.
- `POST /models/unload` releases loaded weights immediately.

## Preserved Datasets (Read-Only)
All existing datasets in `backend/datasets/` are preserved unmodified:
- `backend/datasets/claims/` (ISOT, Fake News, Fake or Real News, Fake News Detection, Multilingual News)
- `backend/datasets/metadata/` (C2PA Public Test Files)
- `backend/datasets/source_images/Coverage/` (200 `.tif` images + masks + labels)
- `backend/datasets/image/` (real/fake `.jpg` images)
- `backend/datasets/video/` (SDFVD2.0 real/fake `.mp4` videos)
- `backend/datasets/audio/` (MLAAD-tiny EN/DE real/fake `.wav` audio)

## Quick Start (Windows 11 PowerShell):

```powershell
# 1. One-time setup
.\scripts\setup_windows.ps1
.\backend\.venv\Scripts\python.exe scripts\download_models.py --all
.\backend\.venv\Scripts\python.exe scripts\validate_datasets.py
.\backend\.venv\Scripts\python.exe scripts\build_knowledge_base.py
.\backend\.venv\Scripts\python.exe scripts\build_source_index.py

# 2. Daily startup (two terminals)
.\scripts\run_backend.ps1
.\scripts\run_frontend.ps1

# 3. Evaluation & tests
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
.\backend\.venv\Scripts\python.exe scripts\evaluate_models.py
```

## Key API Endpoints:
- `GET /health`
- `GET /models/status`, `POST /models/unload`, `GET /models/evaluation`
- `GET /datasets/status`, `GET /datasets/validate`
- `POST /knowledge-base/rebuild`, `POST /source-index/rebuild`
- `POST /investigations`, `GET /investigations`, `GET /investigations/{id}`
- `GET /investigations/{id}/agents`, `GET /investigations/{id}/agents/{agent_id}`
- `GET /investigations/{id}/report`, `GET /investigations/{id}/report/pdf`
- `POST /investigations/{id}/review`

## Known Limitations:
- Academic/hackathon prototype; NOT court-admissible or commercial forensic software.
- PyTorch in `.venv` may install CPU-only (`+cpu`); CUDA wheel can be installed separately (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`) for GPU acceleration on RTX 3050.
- `ExifTool` and `FFprobe` are optional external binaries on PATH; Python fallbacks (`Pillow`, `Mutagen`) work without them.
- `FTIMSDeepFake` models are non-commercial research-only (FaceForensics++ / ASVspoof 2019 LA terms).
- SciFact corpus and 8 GB FEVER Wikipedia dump are NOT bundled.
