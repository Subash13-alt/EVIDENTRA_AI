"""End-to-end multi-agent LangGraph integration test."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from app.config import Settings
from app.schemas import MediaModality
from lead_agent.lead import LeadInvestigationAgent


def test_full_langgraph_pipeline_with_missing_optional_datasets_and_models(tmp_path: Path):
    img_path = tmp_path / "evidence.png"
    Image.new("RGB", (100, 100), color=(90, 90, 90)).save(img_path)

    settings = Settings(
        DATABASE_PATH=str(tmp_path / "integration.db"),
        OLLAMA_BASE_URL="http://127.0.0.1:59999",
    )
    lead = LeadInvestigationAgent(settings)
    output = lead.run_investigation(
        investigation_id="EVD-INTEG-1",
        file_name="evidence.png",
        modality=MediaModality.IMAGE,
        file_path=img_path,
        claim_text="Unverified claim for pipeline test",
    )

    assert set(output["selected_agents"]) == {"image", "claim", "metadata", "source"}
    report = output["lead_report"]
    assert report["investigation_id"] == "EVD-INTEG-1"
    # With missing model/datasets, Lead Agent must remain Inconclusive rather than fabricating certainty
    assert report["classification"] == "Inconclusive"
    assert len(report["agent_trace"]) >= 4
