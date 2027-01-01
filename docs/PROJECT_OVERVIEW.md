# EVIDENTRA AI — Project Overview

EVIDENTRA AI is a modular, local-first multi-agent digital forensic investigation system designed to inspect images, videos, audio recordings, documents, and text claims for potential manipulation, synthetic generation, missing/anomalous provenance, and corroborating or contradicting evidence.

## Design Principles
- **Honest Uncertainty:** Outputs are investigative assessments (`Likely Authentic`, `Suspicious`, `Inconclusive`), never uncalibrated certainty.
- **No Fabricated Results:** Missing pretrained models report `Model Unavailable`; empty knowledge bases or source archives report `Dataset Missing`.
- **Deterministic Fusion:** Numerical checks, conflict detection, and conservative classification run in Python; local Ollama LLMs only format grounded evidence.
- **Forensic Chain of Custody:** Uploaded files are hashed (`SHA-256`) at ingestion without alteration, and all investigation and human-review events are stored in a hash-chained SQLite audit log.
- **Zero Cloud Budget:** Runs locally on Windows 11 with Python 3.11, FastAPI, LangGraph, React/Vite, and local Ollama (`qwen3.5:4b`, `gemma3:latest`, `nomic-embed-text:latest`).
