"""LangGraph investigation state definition."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict

from app.schemas import AgentResultRecord, MediaModality


class InvestigationState(TypedDict, total=False):
    investigation_id: str
    file_path: Optional[str]
    file_name: str
    modality: str
    claim_text: str
    selected_agents: List[str]
    agent_results: Dict[str, Dict[str, Any]]
    fusion_result: Dict[str, Any]
    stage2_notes: List[str]
    lead_report: Dict[str, Any]
    warnings: List[str]
    trace: List[Dict[str, Any]]
    # Optional runtime hook for live DB progress updates (excluded from serialized outputs)
    on_agent_update: Optional[Callable[[str, AgentResultRecord], None]]
