# Video Datasets (`backend/datasets/video/`)

Attach external **evaluation or training** video datasets here.

## Expected Layout
- `real/` — Authentic videos (`.mp4`, `.mov`, `.avi`, `.mkv`)
- `fake/` — Manipulated videos (e.g., FaceForensics++ videos, Celeb-DF v2, DFDC)

## Notes
- Large video archives are excluded from the project ZIP and should be attached externally.
- Run `python scripts/validate_datasets.py` after attaching videos.
