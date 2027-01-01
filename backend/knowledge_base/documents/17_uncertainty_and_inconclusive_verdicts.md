# Uncertainty and Inconclusive Verdicts

## Core Principle
A trustworthy forensic system must communicate genuine uncertainty honestly—without hiding strong primary evidence behind unnecessary `Inconclusive` overrides.

## When `Inconclusive` IS Appropriate
- Primary detectors for the submitted modality genuinely disagree (e.g., one strong real signal vs. one strong fake signal).
- Primary detector scores fall squarely inside an uncertain/borderline band with no corroborating evidence.
- Core input quality is too degraded for reliable inference (e.g., blank frame, unreadable scan with no OCR, ultra-short silent clip).
- All primary specialist agents for the modality were unavailable or failed.

## When `Inconclusive` is NOT Appropriate
- When all applicable primary detectors clearly agree on `REAL` or `FAKE` and only optional/secondary checks are missing (e.g., missing EXIF metadata, no C2PA manifest, no local COVERAGE source match, or no factual claim to verify).
- When `Not Applicable` agents exist for the modality (e.g., Video/Audio agents on a still image, or Source Finder on an audio file).
- Because a benign standard resolution (720p/1080p) or normal file container was detected.

## Execution Status vs. Authenticity Assessment
Always keep two axes separate:
- **Execution status:** `Completed`, `Inconclusive`, `Not Applicable`, `Unavailable`, `Error/Failed`.
- **Authenticity assessment:** `Likely Authentic`, `Suspicious`, `Inconclusive`.
