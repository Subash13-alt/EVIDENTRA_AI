"""Public runner facade for the Lead Investigation Agent."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, MediaModality
from lead_agent.graph import build_investigation_graph


class LeadInvestigationAgent:
    """Coordinates specialist agents using LangGraph and Qwen3.5 4B via Ollama."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.graph = build_investigation_graph(self.settings)

    def run_investigation(
        self,
        investigation_id: str,
        file_name: str,
        modality: MediaModality,
        file_path: Optional[Path] = None,
        claim_text: str = "",
        selected_agents: Optional[List[str]] = None,
        on_agent_update: Optional[Callable[[str, AgentResultRecord], None]] = None,
    ) -> Dict[str, Any]:
        initial_state = {
            "investigation_id": investigation_id,
            "file_name": file_name,
            "file_path": str(file_path) if file_path else None,
            "modality": modality.value,
            "claim_text": claim_text,
            "selected_agents": selected_agents or [],
            "agent_results": {},
            "warnings": [],
            "trace": [],
            "on_agent_update": on_agent_update,
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "selected_agents": final_state.get("selected_agents", []),
            "agent_results": final_state.get("agent_results", {}),
            "lead_report": final_state.get("lead_report", {}),
            "warnings": final_state.get("warnings", []),
        }
