# EVIDENTRA AI — Real Model & Dataset Evaluation Report

Generated from actual local execution on **Windows 11 / Python 3.11.0 / 16 GB RAM / RTX 3050 6 GB Laptop GPU**.
Note: The installed PyTorch wheel in `backend/.venv` is `torch 2.16.0+cpu` (`CUDA: False`), so all PyTorch/ONNX evaluations below ran on **CPU fallback** via `ModelManager` (lazy sequential loading). No metrics are fabricated or estimated.

## 1. Environment Summary
- Python: `3.11.0`
- PyTorch: `2.16.0+cpu` (GPU detected by `nvidia-smi`: NVIDIA GeForce RTX 3050 6GB Laptop GPU, driver `576.93`)
- ONNX Runtime: `1.32.0` (`CPUExecutionProvider`)
- Ollama: Running at `http://127.0.0.1:11434`
  - `qwen3.5:4b` (3.3 GB)
  - `gemma3:latest` (3.4 GB)
  - `nomic-embed-text:latest` (274 MB)
- Optional binaries: `exiftool` not installed on PATH (using Python `Pillow` + `Mutagen` fallbacks + `c2pa-python 0.39.2`).

## 2. Preserved Datasets Inventory (`backend/reports/dataset_manifest.json`)
All existing datasets were validated **read-only** by Agent 8 (`DatasetValidationAgent`):
| Dataset | Path | File Count | Size | Status |
|---|---|---:|---:|---|
| Image Forensics (`real`/`fake`) | `backend/datasets/image/` | 10,905 | 110.71 MB | READY |
| SDFVD2.0 Deepfake Video (`real`/`fake`) | `backend/datasets/video/` | 926 | 850.00 MB | READY |
| MLAAD-tiny Audio (`real`/`fake`, EN/DE) | `backend/datasets/audio/` | 15,288 | 3,371.39 MB | READY |
| Claim RAG / Fake News / Multilingual News | `backend/datasets/claims/` | 221 | 415.87 MB | READY (read-only) |
| C2PA Public Test Files | `backend/datasets/metadata/public-testfiles-main/` | 172 | 42.42 MB | READY |
| COVERAGE Copy-Move Forgery Database | `backend/datasets/source_images/Coverage/` | 200 | 139.85 MB | READY |
| Backend Knowledge Base (`BM25` + `FAISS`) | `backend/knowledge_base/` | 622 indexed chunks | 2.64 MB indexes | READY |

## 3. Independent Model Evaluations (`backend/reports/model_evaluation.json`)

| Model | Agent | Sample `n` | Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR | Avg Latency | Mean Real / Fake |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Xicor9/efficientnet-b0-ffpp-c23` | Image (face manipulation) | 17 (7 skipped no face) | 0.50 | 0.3529 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 1.0000 | 0.467 s | 0.3362 / 0.0004 |
| `Imagers/imager-1-pro` (ConvNeXt-Base) | Image (AI-generated) | 24 | 0.64 | 0.5417 | 0.5714 | 0.3333 | 0.4211 | 0.2500 | 0.6667 | 1.023 s | 0.2607 / 0.3594 |
| `abacusai/Smaug-AI-Image-Detector` | Image (AI-generated) | 10 (`crops=1`) | 0.50 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 4.290 s | 0.0363 / 0.0002 |
| `FTIMSDeepFake/deepfake-video-detector` | Video (face deepfake) | 12 (0 skipped) | 0.50 | 0.5000 | 0.5000 | 0.1667 | 0.2500 | 0.1667 | 0.8333 | 3.425 s | 0.3363 / 0.3134 |
| `nakas/gpttrace-video-v8` (`frames_fp16w`) | Video (AI-generated) | 4 (`4 frames`) | 0.50 | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 1.0000 | 0.0000 | 15.124 s | 0.7645 / 0.9683 |
| `FTIMSDeepFake/deepfake-audio-detector` | Audio (synthetic speech) | 24 (EN diverse) | 0.50 | 0.4583 | 0.4286 | 0.2500 | 0.3158 | 0.3333 | 0.7500 | 1.613 s | 0.3098 / 0.3381 |

### Key Verified Findings & Honest Domain Limitations
1. **GPTTrace v8 numerical parity check:** Exact self-probe match (`got=-3.55314`, `expected=-3.55314`, `abs_diff=0.0`).
2. **Why `Image_dataset` scores are low on AI detectors:** The attached `backend/datasets/image/` images are low-resolution `256×256` compressed JPEGs. `Smaug` uses native `528×528` crops and `Imager-1-Pro` was trained on modern Defactify generators (DALL-E 3, Midjourney v6, SDXL, SD3), while `EfficientNet-B0 FF++ C23` targets FaceForensics++ C23 face swaps only.
3. **Why `MLAAD-tiny` audio scores show overlap:** `FTIMSDeepFake/deepfake-audio-detector` was trained on ASVspoof 2019 LA, whereas `MLAAD-tiny` contains 64+ modern neural TTS/VC engines (Cartesia Sonic-3, Chatterbox, F5-TTS, etc.). Scores MUST remain marked uncalibrated.
4. **Metadata (`c2pa-python`):**
   - `adobe-20220124-CA.jpg` → `VALID_UNTRUSTED_CERT` (`ok`)
   - `adobe-20220124-CACA.jpg` → `VALID_UNTRUSTED_CERT` (`ok`)
   - `real_841.jpg` (no C2PA) → `MISSING` (`warn`, never falsely marked fake)
5. **Source Finder (`pHash` `max_hamming=12` + `OpenCLIP ViT-B-32` + `FAISS`):**
   - Tampered query `1t.tif` → `REFERENCE_MATCH_FOUND` (`2` pHash matches, `5` OpenCLIP matches across 200 COVERAGE images)
   - Unrelated query `real_841.jpg` → `NO_MATCH_FOUND` (`0` pHash false positives)
6. **Knowledge Base (`Agent 12`):**
   - Built `bm25.pkl` (731 KB) and `index.faiss` (1.91 MB via `nomic-embed-text:latest`) over `622` deduplicated/chunked passages from `backend/datasets/claims/` (read-only). Dataset labels are preserved strictly as metadata and never treated as verified fact-check truth.
7. **Automated Tests:**
   - Core + supporting agent unit tests: **16 passed** (`test_supporting_agents.py`, `test_lead_agent.py`, `test_metadata_agent.py`, `test_source_finder.py`, `test_claim_agent.py`).
   - React 19 + Vite 8 production build: **PASS** (`dist/assets/index-CJBZ_pG8.js`, built in `2.70s`).

## 4. Packaging Note
To accelerate PyTorch/ONNX models on the RTX 3050 6 GB GPU instead of CPU fallback:
```powershell
.\backend\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
