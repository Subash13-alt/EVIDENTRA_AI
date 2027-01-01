# Image Forensics Fundamentals

**Type:** Internally authored forensic reference guidance.

Image forensics evaluates whether a digital photograph is consistent with natural camera acquisition, post-processing, splicing, or synthetic generation. No single detector establishes definitive proof of authenticity or manipulation.

## Core Inspection Layers
1. **Pixel & structural integrity:** File format validation, resolution, compression artifacts, noise residuals, and Error Level Analysis (ELA).
2. **Task-specific pretrained detectors:** Facial manipulation detectors (e.g., FaceForensics++ C23 EfficientNet-B0) apply ONLY when a clear frontal face is present. General AI-generated image detectors (e.g., ConvNeXt/Imager-1-Pro, Smaug) target whole-image synthesis.
3. **Provenance & metadata:** EXIF tags, C2PA Content Credentials, and SHA-256 hashes provide supporting context, not sole proof.
4. **Reference matching:** Perceptual hashes (pHash) and visual embeddings (OpenCLIP) check similarity against known local collections.

## Interpretation Rules
- Report AI-generation detection and face manipulation detection separately; never blindly average different task scores.
- Recompression by messaging apps (e.g., WhatsApp) degrades high-frequency signals and strips metadata without proving tampering.
- Official C2PA Specification: https://c2pa.org/specifications/
