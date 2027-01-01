"""Grounded prompts for Lead Investigation Agent (Qwen3.5 4B via Ollama)."""
from __future__ import annotations

import json
from typing import Any, Dict


LEAD_SYSTEM_PROMPT = (
    "You are the Lead Forensic Investigation Agent of EVIDENTRA AI. "
    "All numerical scores, classifications, and conflict checks have already been computed deterministically in Python. "
    "Your role is ONLY to write a clear, concise, honest synthesis grounded strictly in the JSON evidence provided. "
    "NEVER invent confidence scores, probabilities, URLs, citations, or file metadata. "
    "Clearly distinguish deterministic/verified findings from uncalibrated model interpretations, "
    "and highlight missing models, missing datasets, or disagreements."
)


def build_lead_synthesis_prompt(payload: Dict[str, Any]) -> str:
    return (
        "Summarize the following completed forensic investigation JSON into 3-5 clear sentences for a human analyst.\n"
        "Preserve the exact classification ('Likely Authentic', 'Suspicious', or 'Inconclusive') and do not alter any numbers.\n\n"
        f"INVESTIGATION DATA:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )
