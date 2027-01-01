# Specialist Agents Reference

| Agent ID | Name | Primary Inputs | Core Stack | Domain / Integrity Guardrail |
|---|---|---|---|---|
| `image` | Image Forensics | PNG, JPG, WEBP | `Xicor9/efficientnet-b0-ffpp-c23`, OpenCV Haar | Face-manipulation scope only; non-face images flagged as outside domain |
| `video` | Video & Synchronization | MP4, MOV, AVI, MKV | OpenCV frame sampler + `image_agent` | Mean frame score is never presented as a calibrated video probability |
| `audio` | Audio Forensics | WAV, MP3, FLAC, OGG, M4A | `FTIMSDeepFake/deepfake-audio-detector` (`w2v2.onnx`), 16 kHz mono | Reports short/silent audio as unsupported; CPU fallback via ONNX Runtime |
| `claim` | Claim Verification | Claim text | `nomic-embed-text`, FAISS CPU, `rank-bm25`, `qwen3.5:4b` | Searches local `knowledge_base/` only; separates retrieved excerpts from LLM text |
| `metadata` | Metadata & Provenance | Any uploaded file | ExifTool, Pillow, FFprobe, Mutagen, C2PA, SHA-256 | Missing EXIF/C2PA (`UNKNOWN`) is never treated as proof of manipulation |
| `source` | Source Finder | Image / Video keyframe | `ImageHash` (64-bit pHash), Pillow | Searches only `datasets/source_images/originals/`; never claims internet search |
