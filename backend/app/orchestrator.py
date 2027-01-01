"""Background investigation orchestrator bridging FastAPI, SQLite, and LangGraph Lead Agent."""
from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

from app.config import Settings, get_settings
from app.schemas import (
    AgentResultRecord,
    AssessmentClassification,
    ExecutionStatus,
    MediaModality,
)
from lead_agent.lead import LeadInvestigationAgent
from lead_agent.routing import route_agents_for_modality
from services.database_service import DatabaseService
from services.report_service import ReportService

logger = logging.getLogger(__name__)


class InvestigationOrchestrator:
    """Runs multi-agent investigations on a worker pool without blocking the FastAPI event loop."""

    def __init__(
        self,
        db: DatabaseService,
        reports: ReportService,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db
        self.reports = reports
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evidentra-worker")
        self._lead_agent: Optional[LeadInvestigationAgent] = None

    def _get_lead_agent(self) -> LeadInvestigationAgent:
        if self._lead_agent is None:
            self._lead_agent = LeadInvestigationAgent(self.settings)
        return self._lead_agent

    @staticmethod
    def generate_investigation_id() -> str:
        return f"EVD-{uuid.uuid4().hex[:8].upper()}"

    def create_and_schedule(
        self,
        file_name: str,
        file_path: Optional[Path],
        file_size: int,
        modality: MediaModality,
        sha256_hash: str,
        claim_text: str,
        disabled_agents: Optional[List[str]] = None,
        run_sync: bool = False,
    ) -> str:
        inv_id = self.generate_investigation_id()
        agents = route_agents_for_modality(modality, disabled_agents=disabled_agents)
        self.db.create_investigation(
            investigation_id=inv_id,
            file_name=file_name,
            file_path=str(file_path) if file_path else None,
            file_size=file_size,
            media_type=modality,
            sha256_hash=sha256_hash,
            claim_text=claim_text,
            agents=agents,
        )
        if run_sync:
            self._execute_pipeline(inv_id, file_name, file_path, modality, claim_text, agents)
        else:
            try:
                loop = asyncio.get_running_loop()
                loop.run_in_executor(
                    self._executor,
                    self._execute_pipeline,
                    inv_id,
                    file_name,
                    file_path,
                    modality,
                    claim_text,
                    agents,
                )
            except RuntimeError:
                self._executor.submit(
                    self._execute_pipeline,
                    inv_id,
                    file_name,
                    file_path,
                    modality,
                    claim_text,
                    agents,
                )
        return inv_id

    def _execute_pipeline(
        self,
        investigation_id: str,
        file_name: str,
        file_path: Optional[Path],
        modality: MediaModality,
        claim_text: str,
        agents: List[str],
    ) -> None:
        logger.info("Starting investigation %s (%s)", investigation_id, modality.value)
        self.db.update_investigation_status(investigation_id, ExecutionStatus.RUNNING)

        def on_agent_update(agent_id: str, record: AgentResultRecord) -> None:
            self.db.save_agent_result(investigation_id, record)
            if record.execution_status != ExecutionStatus.RUNNING:
                self.db.append_audit_event(
                    investigation_id,
                    f"Agent '{agent_id}' finished: {record.execution_status.value} ({record.finding_status.value})",
                    actor=f"agent:{agent_id}",
                )

        try:
            lead = self._get_lead_agent()
            output = lead.run_investigation(
                investigation_id=investigation_id,
                file_name=file_name,
                modality=modality,
                file_path=file_path,
                claim_text=claim_text,
                selected_agents=agents,
                on_agent_update=on_agent_update,
            )
            lead_report = output.get("lead_report", {})
            classification = AssessmentClassification(
                lead_report.get("classification", AssessmentClassification.INCONCLUSIVE.value)
            )
            verdict_badge = lead_report.get("verdict_badge", "warn")
            warnings = list(output.get("warnings", []))

            self.db.update_investigation_status(
                investigation_id=investigation_id,
                status=ExecutionStatus.COMPLETED,
                verdict=verdict_badge,
                classification=classification,
                stage2_triggered=bool(lead_report.get("stage2_triggered", False)),
                conflict_detected=bool(lead_report.get("conflict_detected", False)),
                warnings=warnings,
                lead_report=lead_report,
            )
            self.db.append_audit_event(
                investigation_id,
                f"Lead Investigator completed: {classification.value}",
                actor="lead_agent",
            )
            detail = self.db.get_investigation(investigation_id)
            if detail:
                self.reports.save_json_report(detail)
        except Exception as exc:
            logger.exception("Investigation %s failed", investigation_id)
            self.db.update_investigation_status(
                investigation_id,
                status=ExecutionStatus.FAILED,
                verdict="warn",
                classification=AssessmentClassification.INCONCLUSIVE,
                warnings=[f"Investigation failed: {exc}"],
            )
            self.db.append_audit_event(
                investigation_id,
                f"Pipeline error: {exc}",
                actor="orchestrator",
            )
