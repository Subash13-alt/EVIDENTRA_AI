# Metadata Analysis Agent (`agents/metadata_agent`)

Specialist agent for file provenance, cryptographic hashing, EXIF/container inspection, and C2PA credential checks.

## Tools
- SHA-256 file hashing (Python `hashlib`)
- `ExifTool` (when installed) with Python `Pillow`, `Mutagen`, and `ffprobe` fallbacks
- `c2pa-python` (optional) with binary JUMBF/C2PA marker inspection fallback

## Core Forensic Rule
Missing EXIF, missing device model, or absent C2PA credentials are recorded strictly as `UNKNOWN` and are **never** treated as proof of manipulation.
