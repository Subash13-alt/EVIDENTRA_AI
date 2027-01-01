"""FastAPI application entrypoint for EVIDENTRA AI."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Ensure backend root is importable when launched via `uvicorn app.main:app`
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import Settings, get_settings
from app.dependencies import get_db_service, get_file_service, get_report_service
from app.logging_config import configure_logging
from app.orchestrator import InvestigationOrchestrator
from app.schemas import (
    AgentResultRecord,
    HealthResponse,
    InvestigationDetail,
    InvestigationSummary,
    MediaModality,
    ReviewerDecisionRequest,
    utc_now_iso,
)
from services.database_service import DatabaseService
from services.file_service import FileService, FileValidationError, compute_sha256_bytes
from services.model_health import check_dataset_readiness, check_local_models
from services.model_loader import detect_compute_environment
from services.report_service import ReportService

configure_logging()
logger = logging.getLogger(__name__)

settings = get_settings()
app = FastAPI(
    title="EVIDENTRA AI Forensic Investigation API",
    description="Multi-agent digital content authenticity & provenance investigation backend.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_orchestrator: Optional[InvestigationOrchestrator] = None


def get_orchestrator(
    db: DatabaseService = Depends(get_db_service),
    reports: ReportService = Depends(get_report_service),
) -> InvestigationOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = InvestigationOrchestrator(db=db, reports=reports, settings=settings)
    return _orchestrator


@app.get("/health", response_model=HealthResponse)
def health_check():
    models = check_local_models(settings)
    datasets = check_dataset_readiness(settings)
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        timestamp=utc_now_iso(),
        gpu=detect_compute_environment(),
        ollama=models["ollama"],
        models={
            "image_detector": models["image_detector"],
            "audio_detector": models["audio_detector"],
        },
        datasets=datasets,
    )


@app.get("/models/status")
def models_status():
    return check_local_models(settings)


@app.get("/tools/status")
def tools_status():
    from services.model_health import check_external_tools

    return check_external_tools(settings)


@app.post("/models/unload")
def models_unload():
    from services.model_manager import get_model_manager

    mgr = get_model_manager(settings)
    mgr.unload_all(heavy_only=False)
    return {"status": "unloaded", "memory": mgr.get_status().get("memory")}


@app.get("/models/evaluation")
def models_evaluation():
    from agents.supporting.model_calibration_agent import ModelCalibrationAgent

    return ModelCalibrationAgent(settings).load_latest_evaluation()


@app.get("/datasets/status")
def datasets_status():
    return check_dataset_readiness(settings)


@app.get("/datasets/validate")
def datasets_validate():
    from agents.supporting.dataset_validation_agent import DatasetValidationAgent

    return DatasetValidationAgent(settings).run_validation(save_manifest=True)


@app.post("/knowledge-base/rebuild")
def knowledge_base_rebuild(only_if_changed: bool = Query(default=False)):
    from agents.supporting.kb_management_agent import KnowledgeBaseManagementAgent

    return KnowledgeBaseManagementAgent(settings).build_indexes(only_if_changed=only_if_changed)


@app.get("/rag/status")
def rag_status():
    from agents.supporting.kb_management_agent import KnowledgeBaseManagementAgent

    return KnowledgeBaseManagementAgent(settings).get_rag_status()


@app.post("/rag/query")
def rag_query(payload: dict = Body(...)):
    from agents.supporting.kb_management_agent import KnowledgeBaseManagementAgent

    question = str(payload.get("query") or payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Provide a non-empty 'query' or 'question' string.")
    top_k = int(payload.get("top_k") or 5)
    return KnowledgeBaseManagementAgent(settings).query_rag(question, top_k=top_k)


@app.post("/source-index/rebuild")
def source_index_rebuild():
    from agents.source_finder_agent.image_indexer import build_clip_faiss_index, build_reference_index

    src_root = settings.datasets_dir / "source_images"
    entries = build_reference_index(src_root, src_root / "reference_index.json")
    clip_count, clip_err = build_clip_faiss_index(src_root, settings)
    return {
        "phash_indexed": len(entries),
        "collections": sorted({e["collection"] for e in entries}),
        "clip_indexed": clip_count,
        "clip_error": clip_err,
    }


@app.post("/investigations", response_model=InvestigationSummary, status_code=201)
async def create_investigation(
    file: Optional[UploadFile] = File(default=None),
    claim: str = Form(default=""),
    offline_agents: str = Form(default=""),
    as_document: bool = Form(default=False),
    sync: bool = Query(default=False, description="Run investigation synchronously (useful for tests/CLI)"),
    file_service: FileService = Depends(get_file_service),
    db: DatabaseService = Depends(get_db_service),
    orchestrator: InvestigationOrchestrator = Depends(get_orchestrator),
):
    claim_clean = (claim or "").strip()
    if file is None and not claim_clean:
        raise HTTPException(status_code=400, detail="Provide an uploaded file, a text claim, or both.")

    disabled: List[str] = []
    if offline_agents.strip():
        try:
            parsed = json.loads(offline_agents)
            if isinstance(parsed, list):
                disabled = [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            disabled = [x.strip() for x in offline_agents.split(",") if x.strip()]

    temp_id = orchestrator.generate_investigation_id()
    if file is not None:
        try:
            saved_path, safe_name, size, modality, sha256_hex = await file_service.save_upload(file, temp_id)
            if as_document and modality == MediaModality.IMAGE:
                modality = MediaModality.DOCUMENT
        except FileValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        saved_path = None
        safe_name = "Text claim"
        size = len(claim_clean.encode("utf-8"))
        modality = MediaModality.TEXT
        sha256_hex = compute_sha256_bytes(claim_clean.encode("utf-8"))

    inv_id = orchestrator.create_and_schedule(
        file_name=safe_name,
        file_path=saved_path,
        file_size=size,
        modality=modality,
        sha256_hash=sha256_hex,
        claim_text=claim_clean,
        disabled_agents=disabled,
        run_sync=sync,
    )
    summary = db.get_investigation(inv_id)
    if not summary:
        raise HTTPException(status_code=500, detail="Investigation record could not be created.")
    return InvestigationSummary(**summary.model_dump(exclude={"agent_results", "lead_report"}))


@app.get("/investigations", response_model=List[InvestigationSummary])
def list_investigations(db: DatabaseService = Depends(get_db_service)):
    return db.list_investigations()


@app.get("/investigations/{investigation_id}", response_model=InvestigationDetail)
def get_investigation(investigation_id: str, db: DatabaseService = Depends(get_db_service)):
    detail = db.get_investigation(investigation_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    return detail


@app.get("/investigations/{investigation_id}/agents")
def get_investigation_agents(investigation_id: str, db: DatabaseService = Depends(get_db_service)):
    detail = db.get_investigation(investigation_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    return {
        "investigation_id": detail.id,
        "status": detail.status.value,
        "agent_statuses": {k: v.value for k, v in detail.agent_statuses.items()},
        "agents": {k: v.model_dump() for k, v in detail.agent_results.items()},
    }


@app.get("/investigations/{investigation_id}/agents/{agent_id}", response_model=AgentResultRecord)
def get_investigation_agent(
    investigation_id: str,
    agent_id: str,
    db: DatabaseService = Depends(get_db_service),
):
    detail = db.get_investigation(investigation_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    rec = detail.agent_results.get(agent_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' was not scheduled for '{investigation_id}'.")
    return rec


@app.get("/investigations/{investigation_id}/report")
def get_investigation_report(
    investigation_id: str,
    db: DatabaseService = Depends(get_db_service),
    reports: ReportService = Depends(get_report_service),
):
    detail = db.get_investigation(investigation_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    payload = reports.build_report_payload(detail)
    reports.save_json_report(detail)
    return JSONResponse(content=payload)


@app.get("/investigations/{investigation_id}/report/pdf")
def get_investigation_report_pdf(
    investigation_id: str,
    db: DatabaseService = Depends(get_db_service),
    reports: ReportService = Depends(get_report_service),
):
    detail = db.get_investigation(investigation_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.")
    pdf_path = reports.generate_pdf_report(detail)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{investigation_id}_forensic_report.pdf",
    )


@app.post("/investigations/{investigation_id}/review", response_model=InvestigationDetail)
def submit_review(
    investigation_id: str,
    body: ReviewerDecisionRequest,
    db: DatabaseService = Depends(get_db_service),
):
    valid_actions = {"Confirmed", "Overridden", "Escalated"}
    if body.action not in valid_actions:
        raise HTTPException(status_code=400, detail=f"Action must be one of {sorted(valid_actions)}.")
    if body.action in {"Overridden", "Escalated"} and not body.note.strip():
        raise HTTPException(status_code=400, detail="A reviewer note is required to override or escalate.")
    try:
        return db.record_review(
            investigation_id=investigation_id,
            action=body.action,
            verdict=body.verdict,
            note=body.note.strip(),
            reviewer_id=body.reviewer_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Investigation '{investigation_id}' not found.") from exc


@app.get("/investigations/{investigation_id}/media")
def get_investigation_media(investigation_id: str, db: DatabaseService = Depends(get_db_service)):
    file_path = db.get_file_path(investigation_id)
    if not file_path or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found for this investigation.")
    return FileResponse(path=str(file_path))


@app.get("/artifacts/{filename}")
def get_artifact(filename: str):
    safe = Path(filename).name
    target = (settings.uploads_dir / "artifacts" / safe).resolve()
    artifacts_root = (settings.uploads_dir / "artifacts").resolve()
    if artifacts_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path=str(target))
