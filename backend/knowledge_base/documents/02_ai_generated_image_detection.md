# AI-Generated Image Detection

**Type:** Internally authored forensic reference guidance.

AI-generated image detectors look for statistical, textural, and spectral fingerprints introduced by diffusion models, GANs, and autoregressive generators (e.g., DALL-E, Midjourney, Stable Diffusion, SDXL).

## Known Limitations
- **Unseen generators:** Detectors trained on older generators may miss newer synthesis pipelines.
- **JPEG recompression and resizing:** Low-resolution thumbnails (e.g., 256×256) and heavy social-media compression can mask synthetic artifacts and cause false negatives.
- **Uncalibrated scores:** Softmax outputs are raw model signals, not calibrated probabilities of authorship.
- **False positives:** Heavily denoised smartphone photos, HDR processing, CGI renders, and digital illustrations can trigger elevated scores.

## Best Practice
Combine AI-image detector signals with metadata/C2PA inspection, source matching, and human visual review. Never state that a raw score alone proves an image is AI-generated.
