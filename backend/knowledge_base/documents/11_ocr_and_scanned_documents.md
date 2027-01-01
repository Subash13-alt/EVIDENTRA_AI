# OCR and Scanned Document Analysis

## Purpose
When PDFs contain rasterized pages or evidence is submitted as a scanned image (PNG/JPG), optical character recognition (OCR) converts visual glyphs into readable text for downstream inspection and claim or AI-text analysis.

## Quality Factors Affecting OCR
- **Resolution:** Scans below 150–200 DPI degrade small fonts, punctuation, and numeric accuracy.
- **Skew, warp, and shadows:** Mobile phone photos of paper documents introduce perspective distortion and uneven lighting.
- **Compression and blur:** Low-quality JPEGs and out-of-focus captures introduce character substitutions (e.g., `O` vs `0`, `rn` vs `m`).

## Handling Unavailable OCR
- If the local Tesseract OCR binary is not installed in the environment, report OCR status honestly as `Unavailable` rather than returning empty text silently or failing the entire document investigation.
- Structural PDF metadata checks and image-level forensics can still run on scanned files when OCR is unavailable.

## Downstream Caveats
- Always flag OCR-derived text clearly before passing it to claim verification or AI-generated text detection.
- OCR spelling errors and broken sentence boundaries can distort AI-text detector probabilities and cause missed factual claims.
