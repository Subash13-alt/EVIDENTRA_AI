"""Shared Pydantic schemas for EVIDENTRA AI API and orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StandardExecutionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    ERROR = "ERROR"


class ExecutionStatus(str, Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    MODEL_UNAVAILABLE = "Model Unavailable"
    DATASET_MISSING = "Dataset Missing"
    NOT_IMPLEMENTED = "Not Implemented"
    NOT_APPLICABLE = "Not Applicable"
    INSUFFICIENT_DATA = "Insufficient Data"


class FindingSeverity(str, Enum):
    VERIFIED = "ok"
    SUSPICIOUS = "bad"
    INCONCLUSIVE = "warn"


class AssessmentClassification(str, Enum):
    LIKELY_AUTHENTIC = "Likely Authentic"
    SUSPICIOUS = "Suspicious"
    INCONCLUSIVE = "Inconclusive"


class MediaModality(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    DOCUMENT = "document"
    TEXT = "text"


class AuditEvent(BaseModel):
    action: str
    time: str
    actor: str = "system"
    prev: str
    hash: str
    payload_hash: str = ""


class AgentResultRecord(BaseModel):
    investigation_id: str = ""
    agent_id: str
    agent_name: str
    execution_status: ExecutionStatus = ExecutionStatus.PENDING
    standard_status: Optional[StandardExecutionStatus] = None
    applicable: bool = True
    finding_status: FindingSeverity = FindingSeverity.INCONCLUSIVE
    score: Optional[float] = None  # Never fabricated; None when unavailable or non-probabilistic
    raw_score: Optional[float] = None
    calibrated_confidence: Optional[float] = None  # Strictly None unless validated on labelled dataset
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    predicted_class: Optional[str] = None
    summary: str = ""
    explanation: str = ""
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    models_used: List[Dict[str, Any]] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    artifacts: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
    error_message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[int] = None
    processing_time: Optional[float] = None

    def model_post_init(self, __context: Any) -> None:
        # Synchronize standardized fields with legacy fields without fabricating certainty
        if self.raw_score is None and self.score is not None:
            self.raw_score = self.score
        if self.score is None and self.raw_score is not None:
            self.score = self.raw_score
        if not self.explanation and self.summary:
            self.explanation = self.summary
        if self.error_message is None and self.error is not None:
            self.error_message = self.error
        if self.error is None and self.error_message is not None:
            self.error = self.error_message
        if self.processing_time is None and self.duration_ms is not None:
            self.processing_time = round(self.duration_ms / 1000.0, 3)
        if not self.model_name and self.models_used:
            primary = self.models_used[0]
            self.model_name = str(primary.get("model") or "") or None
            if not self.model_version and primary.get("version"):
                self.model_version = str(primary.get("version"))
        if self.standard_status is None:
            mapping = {
                ExecutionStatus.FAILED: StandardExecutionStatus.ERROR,
                ExecutionStatus.MODEL_UNAVAILABLE: StandardExecutionStatus.MODEL_UNAVAILABLE,
                ExecutionStatus.DATASET_MISSING: StandardExecutionStatus.INSUFFICIENT_DATA,
                ExecutionStatus.INSUFFICIENT_DATA: StandardExecutionStatus.INSUFFICIENT_DATA,
                ExecutionStatus.NOT_APPLICABLE: StandardExecutionStatus.NOT_APPLICABLE,
                ExecutionStatus.NOT_IMPLEMENTED: StandardExecutionStatus.ERROR,
            }
            if not self.applicable:
                self.standard_status = StandardExecutionStatus.NOT_APPLICABLE
            elif self.execution_status in mapping:
                self.standard_status = mapping[self.execution_status]
            elif self.execution_status == ExecutionStatus.COMPLETED:
                self.standard_status = (
                    StandardExecutionStatus.INCONCLUSIVE
                    if self.finding_status == FindingSeverity.INCONCLUSIVE
                    else StandardExecutionStatus.SUCCESS
                )
            else:
                self.standard_status = StandardExecutionStatus.INCONCLUSIVE


class ReviewerDecisionRequest(BaseModel):
    action: str = Field(..., description="Confirmed | Overridden | Escalated")
    verdict: Optional[str] = Field(default=None, description="ok | bad | warn or classification label")
    note: str = Field(default="", max_length=2000)
    reviewer_id: str = Field(default="local-analyst", max_length=100)


class InvestigationSummary(BaseModel):
    id: str
    file: str
    size: int
    type: MediaModality
    hash: str
    claim: str = ""
    date: str
    status: ExecutionStatus
    verdict: str  # 'ok' | 'bad' | 'warn' for UI badge compatibility
    classification: AssessmentClassification = AssessmentClassification.INCONCLUSIVE
    agents: List[str] = Field(default_factory=list)
    agent_statuses: Dict[str, ExecutionStatus] = Field(default_factory=dict)
    review: str = "Pending"
    override: Optional[str] = None
    review_note: Optional[str] = None
    stage2_triggered: bool = False
    conflict_detected: bool = False
    warnings: List[str] = Field(default_factory=list)
    audit: List[AuditEvent] = Field(default_factory=list)
    media_url: Optional[str] = None


class InvestigationDetail(InvestigationSummary):
    agent_results: Dict[str, AgentResultRecord] = Field(default_factory=dict)
    lead_report: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    timestamp: str
    gpu: Dict[str, Any]
    ollama: Dict[str, Any]
    models: Dict[str, Any]
    datasets: Dict[str, Any]
