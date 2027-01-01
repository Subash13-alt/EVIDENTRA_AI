"""API endpoint validation, error handling, and report generation tests."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import httpx
from PIL import Image

from app.dependencies import get_db_service, get_file_service, get_report_service
from app.main import app, get_orchestrator
from app.orchestrator import InvestigationOrchestrator
from services.database_service import DatabaseService
from services.file_service import FileService
from services.report_service import ReportService


def _run_with_client(tmp_path: Path, coro_fn):
    db = DatabaseService(db_path=tmp_path / "api_test.db")
    fs = FileService()
    rs = ReportService()
    orch = InvestigationOrchestrator(db=db, reports=rs)

    app.dependency_overrides[get_db_service] = lambda: db
    app.dependency_overrides[get_file_service] = lambda: fs
    app.dependency_overrides[get_report_service] = lambda: rs
    app.dependency_overrides[get_orchestrator] = lambda: orch

    async def runner():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            await coro_fn(client)

    try:
        asyncio.run(runner())
    finally:
        app.dependency_overrides.clear()


def test_health_and_models_status(tmp_path: Path):
    async def check(client: httpx.AsyncClient):
        r1 = await client.get("/health")
        assert r1.status_code == 200
        body = r1.json()
        assert body["status"] == "ok"
        assert "gpu" in body and "ollama" in body and "models" in body and "datasets" in body

        r2 = await client.get("/models/status")
        assert r2.status_code == 200
        assert "image_detector" in r2.json()

    _run_with_client(tmp_path, check)


def test_rejects_empty_submission_and_spoofed_signature(tmp_path: Path):
    async def check(client: httpx.AsyncClient):
        r_empty = await client.post("/investigations", data={"claim": ""})
        assert r_empty.status_code == 400

        # Spoofed .png extension with invalid magic bytes
        r_spoof = await client.post(
            "/investigations",
            files={"file": ("evil.png", io.BytesIO(b"MZ_NOT_A_PNG_FILE"), "image/png")},
            data={"claim": ""},
        )
        assert r_spoof.status_code == 400
        assert "signature" in r_spoof.json()["detail"].lower()

    _run_with_client(tmp_path, check)


def test_sync_image_investigation_review_and_pdf_report(tmp_path: Path):
    async def check(client: httpx.AsyncClient):
        buf = io.BytesIO()
        Image.new("RGB", (96, 96), color=(80, 120, 160)).save(buf, format="PNG")
        buf.seek(0)

        resp = await client.post(
            "/investigations?sync=true",
            files={"file": ("sample.png", buf, "image/png")},
            data={"claim": "Sample test claim"},
        )
        assert resp.status_code == 201
        inv_id = resp.json()["id"]

        detail = (await client.get(f"/investigations/{inv_id}")).json()
        assert detail["status"] == "Completed"
        assert "image" in detail["agent_results"]

        agents_resp = await client.get(f"/investigations/{inv_id}/agents")
        assert agents_resp.status_code == 200

        rev = await client.post(
            f"/investigations/{inv_id}/review",
            json={"action": "Confirmed", "note": "Verified in test"},
        )
        assert rev.status_code == 200
        assert rev.json()["review"] == "Confirmed"

        rep_json = await client.get(f"/investigations/{inv_id}/report")
        assert rep_json.status_code == 200
        assert rep_json.json()["investigation_id"] == inv_id

        rep_pdf = await client.get(f"/investigations/{inv_id}/report/pdf")
        assert rep_pdf.status_code == 200
        assert rep_pdf.headers["content-type"] == "application/pdf"
        assert rep_pdf.content.startswith(b"%PDF")

    _run_with_client(tmp_path, check)
