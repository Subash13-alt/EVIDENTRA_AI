# Multi-Agent Evidence Fusion Policy

## Modality-Aware Primary Agents
Evidence fusion must respect the input modality rather than enforcing an arbitrary minimum number of responding agents:
- **Image:** Primary specialist is `image`; supporting checks are `metadata`, `source`, and `claim` (when present).
- **Video:** Primary specialist is `video` (which already covers frame-level inspection without double-counting the mirrored `image` record); supporting checks are `metadata`, `source`, and `claim`.
- **Audio:** Primary specialist is `audio`; supporting checks are `metadata` and `claim` (when ASR or manual text is available). `source` is `Not Applicable`.
- **Document:** Primary specialist is `document` (combining structural checks and AI-text detection separately); supporting checks are `metadata` and `claim`. `source` is `Not Applicable`.
- **Text:** Primary specialist is `claim`; supporting check is `metadata`.

## Fusion Guardrails
- Never combine scores from unrelated forensic tasks (e.g., AI-image generation vs. FaceForensics++ facial manipulation) using a naive `max()` that overwrites unanimous `REAL` predictions.
- Never allow absent EXIF/C2PA, `NO_MATCH_FOUND` in a 200-image reference corpus, or `Not Applicable` Claim RAG to override a clear primary verdict.
- Track exact agent execution counts: `total_specialist_agents`, `scheduled_agents`, `applicable_agents`, `completed_agents`, `verified_or_flagged_agents`, `inconclusive_agents`, `not_applicable_agents`, `unavailable_agents`, and `failed_agents`.
- Escalate to Stage 2 cross-modal review only for genuine conflicts, severe anomalies, or borderline primary evidence.
