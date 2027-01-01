# Audio Datasets (`backend/datasets/audio/`)

Attach external **evaluation or training** audio datasets here (e.g., **ASVspoof 2019 LA**).

## Expected Layout
- `real/` — Bona fide speech recordings (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`)
- `fake/` — Spoofed / TTS / Voice-Conversion audio recordings

## Notes
- `FTIMSDeepFake/deepfake-audio-detector` was trained on ASVspoof 2019 LA.
- Run `python scripts/validate_datasets.py` after attaching audio samples.
