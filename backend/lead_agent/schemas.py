"""Pydantic schemas for Lead Investigation Agent outputs."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from app.schemas import AssessmentClassification


class EvidenceFusionResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    classification: AssessmentClassification
    verdict_badge: str  # 'ok' | 'bad' | 'warn'
    fused_score: Optional[float] = None
    score_calibrated: bool = False
    modality: Optional[str] = None
    primary_agents_evaluated: List[str] = Field(default_factory=list)
    agent_counts: Dict[str, int] = Field(default_factory=dict)
    conflict_detected: bool = False
    stage2_triggered: bool = False
    disagreements: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    error_evidence: List[str] = Field(default_factory=list)
    not_applicable_agents: List[str] = Field(default_factory=list)
    verified_findings: List[str] = Field(default_factory=list)
    model_interpretations: List[str] = Field(default_factory=list)
    reasoning_steps: List[str] = Field(default_factory=list)


class LeadInvestigationReport(BaseModel):
    investigation_id: str
    classification: AssessmentClassification
    verdict_badge: str
    fused_score: Optional[float] = None
    agent_counts: Dict[str, int] = Field(default_factory=dict)
    conflict_detected: bool = False
    stage2_triggered: bool = False
    summary: str
    llm_model_used: Optional[str] = None
    fusion: EvidenceFusionResult
    stage2_notes: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)
