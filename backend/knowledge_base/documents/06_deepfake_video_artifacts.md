# Deepfake Video Artifacts

## Purpose
This reference summarizes visual and temporal cues associated with facial reenactment, face swapping, and lip-sync deepfake videos, along with common benign causes of similar artifacts.

## Typical Indicators
- **Facial boundary blending:** Color tone shifts, haloing, or sudden sharpness changes along the jawline, cheeks, or hairline when a synthetic face is pasted over a target frame.
- **Temporal flickering:** Frame-to-frame jitter in eye alignment, nose bridge shading, teeth rendering, or skin texture under mild head motion.
- **Lighting and geometry mismatches:** Specular highlights in the eyes or forehead that do not match the surrounding scene light direction or head pose.
- **Lip-sync desynchronization:** Phoneme-to-viseme mismatch during speech segments, often caused by generative audio-to-video alignment or re-encoding drift.
- **Compression masking:** Heavy H.264/H.265 recompression (such as social media transcoding) removes high-frequency traces and can lower detector confidence without proving authenticity or forgery.

## Benign Causes (Do Not Overclaim)
- Standard video resolutions (1280x720, 1920x1080) and common frame rates (24, 30, 60 fps) are normal camera and screen-capture formats and MUST NOT be treated as evidence of manipulation or force an Inconclusive verdict when primary detectors agree.
- Low-light sensor noise, motion blur, beauty filters, or aggressive sharpening can produce smoothing artifacts resembling synthetic texture.
- Frame-rate conversion or network streaming packet loss can cause temporary ghosting or desync.

## Forensic Interpretation Rule
Report deepfake detector outputs as calibrated or raw probabilities with model provenance. Treat conflicting or borderline scores as `Inconclusive`, never as proof of manipulation. Combine facial detectors (such as FaceForensics++ trained models) with temporal/generalist detectors and audio checks when speech is present.
