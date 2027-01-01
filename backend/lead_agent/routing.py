"""Modality-to-specialist routing logic matching EVIDENTRA AI frontend workflow."""
from __future__ import annotations

from typing import Dict, List

from app.schemas import MediaModality


MODALITY_AGENT_ROUTING: Dict[MediaModality, List[str]] = {
    MediaModality.IMAGE: ["image", "claim", "metadata", "source"],
    MediaModality.VIDEO: ["image", "video", "audio", "claim", "metadata", "source"],
    MediaModality.AUDIO: ["audio", "claim", "metadata"],
    MediaModality.DOCUMENT: ["document", "claim", "metadata"],
    MediaModality.TEXT: ["claim", "metadata"],
}


def route_agents_for_modality(modality: MediaModality, disabled_agents: List[str] | None = None) -> List[str]:
    disabled = set(disabled_agents or [])
    base = MODALITY_AGENT_ROUTING.get(modality, ["claim", "metadata"])
    return [a for a in base if a not in disabled]
