# System Architecture

EVIDENTRA AI separates presentation, ingestion, orchestration, specialist inference, and tamper-evident persistence:

```
React 19 + Vite (http://localhost:5173)
        |  HTTP + JSON / Multipart
FastAPI Backend (http://127.0.0.1:8000)
        |-- FileService (extension, size, magic-byte validation, SHA-256)
        |-- DatabaseService (SQLite investigations, agent_results, SHA-256 audit chain)
        |-- ThreadPoolExecutor (non-blocking background execution)
        v
LangGraph Lead Investigation Agent (lead_agent/graph.py)
        |-- Intake -> Modality Routing -> Specialist Execution -> Deterministic Fusion
        |-- Conditional Stage 2 Cross-Modal Check (when specialists conflict or score borderline)
        |-- Report Synthesis (Ollama qwen3.5:4b or deterministic fallback)
        v
Six Independent Specialist Agents
  1. Image Detection Agent      (Xicor9/efficientnet-b0-ffpp-c23 + OpenCV Haar)
  2. Video Detection Agent      (OpenCV frame sampling + Image Agent + consistency checks)
  3. Audio Detection Agent      (FTIMSDeepFake/deepfake-audio-detector ONNX)
  4. Claim Verification Agent   (BM25 + FAISS CPU + Nomic Embed + Qwen3.5 4B)
  5. Metadata Analysis Agent    (SHA-256 + ExifTool/Pillow/Mutagen/FFprobe + C2PA)
  6. Source Finder Agent        (ImageHash pHash over local reference images)
```

## Memory Management (16 GB RAM Target)
`services/model_loader.py` uses lazy loading and unloads prior heavy PyTorch/ONNX models before loading another heavy checkpoint, while Ollama requests pass `keep_alive: "2m"` so local LLMs do not pin RAM indefinitely.
