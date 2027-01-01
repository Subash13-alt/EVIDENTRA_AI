# FastAPI REST API Documentation

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs` when the backend is running.

## Endpoints

- `GET /health` — Backend status, CUDA GPU & VRAM detection, Ollama health, model availability, and dataset readiness.
- `GET /models/status` — Detailed local model availability (`image_detector`, `audio_detector`, `ollama`, `compute`).
- `POST /investigations` — Multipart form submission (`file` optional, `claim` optional, `offline_agents` optional JSON/CSV, `?sync=true` optional). Validates file size, extension, and magic-byte signature, computes SHA-256, and schedules LangGraph execution.
- `GET /investigations` — Lists persisted investigations ordered newest-first.
- `GET /investigations/{investigation_id}` — Full investigation status, specialist results, lead report, and audit trail.
- `GET /investigations/{investigation_id}/agents` — Status and findings map for all scheduled agents.
- `GET /investigations/{investigation_id}/agents/{agent_id}` — Individual specialist agent record.
- `GET /investigations/{investigation_id}/report` — Complete structured JSON forensic report.
- `GET /investigations/{investigation_id}/report/pdf` — Generates and streams a downloadable ReportLab PDF report.
- `POST /investigations/{investigation_id}/review` — Records human reviewer decision (`Confirmed`, `Overridden`, `Escalated`) into SQLite and the SHA-256 hash chain.
- `GET /investigations/{investigation_id}/media` — Serves the original uploaded media file for UI preview.
- `GET /artifacts/{filename}` — Serves generated PNG artifacts (face bounding boxes, saliency overlays, sampled video frames).
