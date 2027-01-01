# Lead Investigation Agent (`lead_agent`)

LangGraph-based investigation coordinator fusing specialist evidence and synthesizing grounded reports via Ollama (`qwen3.5:4b`).

## Workflow
1. **Intake:** Records modality, file name, and claim text.
2. **Routing:** Selects relevant specialists by modality (`image`, `video`, `audio`, `document`, `text`).
3. **Specialist Execution:** Runs each specialist and emits status updates.
4. **Deterministic Evidence Fusion:** Computes conflict flags, missing-evidence notices, and conservative classification (`Likely Authentic`, `Suspicious`, `Inconclusive`) in Python.
5. **Conditional Stage-2 Check:** Triggers cross-modal disagreement check when specialists conflict or scores are borderline.
6. **Report Synthesis:** Formats verified JSON findings with `qwen3.5:4b` (or deterministic fallback if Ollama is offline).
