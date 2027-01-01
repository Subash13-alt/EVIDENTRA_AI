# Windows 11 Installation & Execution Guide

## Prerequisites
- Windows 11 (16 GB RAM recommended; optional NVIDIA GPU with CUDA)
- Python 3.11
- Node.js 20+ & npm
- Ollama installed and running (`ollama serve`)
- Optional recommended binaries on PATH: `ffmpeg`, `ffprobe`, `exiftool`

## Step-by-Step Setup

1. Extract `EVIDENTRA_AI_COMPLETE.zip` and open PowerShell inside `EVIDENTRA_AI/`.
2. Run the automated setup script (creates `backend\.venv`, installs Python & npm packages, copies `.env` files):

```powershell
.\scripts\setup_windows.ps1
```

3. Verify Ollama models:

```powershell
ollama list
```

Ensure `qwen3.5:4b`, `gemma3:latest`, and `nomic-embed-text:latest` appear.

4. Download pretrained image and audio detection weights:

```powershell
.\backend\.venv\Scripts\python.exe scripts\download_models.py --all
```

5. Attach external datasets to `backend\datasets\` and `backend\knowledge_base\documents\`, then validate:

```powershell
.\backend\.venv\Scripts\python.exe scripts\validate_datasets.py
.\backend\.venv\Scripts\python.exe scripts\build_knowledge_base.py
```

6. Start the backend (Terminal 1):

```powershell
.\scripts\run_backend.ps1
```

7. Start the frontend (Terminal 2):

```powershell
.\scripts\run_frontend.ps1
```

8. Open the application:
- Frontend UI: `http://localhost:5173`
- Backend API: `http://127.0.0.1:8000`
- Swagger Docs: `http://127.0.0.1:8000/docs`
