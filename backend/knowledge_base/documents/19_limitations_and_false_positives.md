# Limitations and False Positives in Digital Forensics

## Inherent Detector Limitations
Every pretrained forensic model is vulnerable to domain shift, post-processing, and calibration drift. High raw probabilities do not guarantee real-world accuracy outside benchmark distributions.

## Common False-Positive Triggers
- **Images:** Heavy JPEG compression, screenshots, AI upscaling/denoising built into smartphone cameras, portrait mode blur, filters, and graphic design exports.
- **Videos:** Social media transcoding, frame-rate conversion, stabilization smoothing, poor lighting, and small/occluded faces.
- **Audio:** Bluetooth/VoIP codecs, background noise reduction, echoing rooms, clipped microphones, and non-speech music.
- **Documents / AI Text:** Formal business templates, academic citations, ESL writing, OCR typos, short snippets, and heavily edited drafts.

## Common False-Negative Triggers
- Novel generative models released after detector training cutoffs.
- Manual splicing followed by re-compression or printing and re-scanning.
- Partial edits covering a small fraction of a large image, video, or document.

## Ethical Standard
Present findings probabilistically and neutrally. Recommend human forensic review for consequential decisions, and avoid definitive claims of guilt, fraud, or guaranteed authenticity.
