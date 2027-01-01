# External Dataset Setup Guide

EVIDENTRA AI ships **without** large datasets so the project ZIP stays lightweight. Live investigations work immediately on user-uploaded files even before optional datasets are attached.

## 1. Directory Mapping

| Category | Directory | Expected Contents | Supported Formats |
|---|---|---|---|
| Image Evaluation / Training | `backend/datasets/image/real/` & `fake/` | FaceForensics++ real & manipulated face images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` |
| Video Evaluation / Training | `backend/datasets/video/real/` & `fake/` | FaceForensics++ / deepfake video samples | `.mp4`, `.mov`, `.avi`, `.mkv` |
| Audio Evaluation / Training | `backend/datasets/audio/real/` & `fake/` | ASVspoof 2019 LA real & spoofed speech | `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a` |
| Claim Evaluation Benchmark | `backend/datasets/claims/` | FEVER (`fever_dev.jsonl`, etc.) | `.jsonl`, `.json`, `.csv`, `.tsv` |
| Metadata Reference Samples | `backend/datasets/metadata/` | Sample metadata JSON records | `.json` |
| Source Finder Reference Collection | `backend/datasets/source_images/originals/` | Trusted original reference images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` |
| Claim RAG Knowledge Base | `backend/knowledge_base/documents/` | Fact-check articles / evidence passages | `.txt`, `.md`, `.json`, `.jsonl`, `.csv` |

## 2. Attaching Datasets
1. Copy or extract each dataset into its corresponding folder above.
2. Never place live uploaded evidence into `backend/datasets/`; uploaded user files are automatically stored in `backend/uploads/`.
3. No model training is triggered automatically when datasets are added.

## 3. Validating Attached Datasets
Run from the project root:

```powershell
python scripts/validate_datasets.py
```

(Or `python backend/scripts/validate_datasets.py`).

## 4. Building Local Knowledge Base & Source Indexes
After adding documents to `backend/knowledge_base/documents/`:

```powershell
python scripts/build_knowledge_base.py
```

For `backend/datasets/source_images/originals/`, `SourceFinderAgent` automatically refreshes `reference_index.json` when new reference images are added.
