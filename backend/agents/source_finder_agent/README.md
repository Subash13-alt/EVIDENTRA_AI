# Source Finder Agent (`agents/source_finder_agent`)

Specialist agent for perceptual-hash similarity matching against a locally supplied reference-image archive.

## Scope & Integrity
- Uses `ImageHash` (64-bit pHash) and `Pillow` over `backend/datasets/source_images/originals/`.
- Persists hash index in `backend/datasets/source_images/reference_index.json`.
- Explicitly limited to local reference images; never claims internet-wide reverse image search.
- Returns `Dataset Missing` cleanly when `originals/` has no reference images.
