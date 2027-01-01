# Image Datasets (`backend/datasets/image/`)

Attach external **evaluation or training** image datasets here (NOT uploaded user evidence, which goes to `backend/uploads/`).

## Expected Layout
- `real/` — Authentic/bona fide face images (`.png`, `.jpg`, `.jpeg`, `.webp`)
- `fake/` — Manipulated face images (e.g., FaceForensics++ C23/C40 extracted frames, DeepFake, FaceSwap, Face2Face, NeuralTextures)

## Notes
- Do not mix training, validation, and evaluation splits.
- Image Detection Agent runs on uploaded files even when these folders are empty.
- Run `python scripts/validate_datasets.py` after attaching images.
