# Source Finder Reference Images (`backend/datasets/source_images/`)

Place trusted/original reference images inside `originals/` for local perceptual-hash (`pHash`) similarity matching by the **Source Finder Agent**.

## Notes
- Supported formats: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`.
- `reference_index.json` is rebuilt automatically when images are added to `originals/`.
- Source Finder searches **only** this local collection and never claims to search the open internet.
