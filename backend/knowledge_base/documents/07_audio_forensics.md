# Audio Forensics Fundamentals

## Purpose
Audio forensics assesses the integrity, recording characteristics, and authenticity of speech and environmental recordings using acoustic inspection, container metadata, and pretrained spoof detectors.

## Key Evidence Domains
- **Signal and container properties:** Sample rate, bit depth, channel count, codec, duration, and clipping ratio. Unexpected resampling or multiple lossy re-encodes reduce usable forensic signal.
- **Background noise continuity:** Sudden drops to digital silence, abrupt noise-floor shifts, or inconsistent room reverberation across utterances can indicate splicing or overdubbing.
- **Spectral consistency:** Missing high-frequency energy above typical vocoder cutoffs, checkerboard spectral patterns, or harmonic discontinuities may suggest synthesis or aggressive codec compression.
- **Neural anti-spoofing scores:** Pretrained models such as Wav2Vec2-XLS-R trained on ASVspoof 2019 LA evaluate speech embeddings for synthetic vs. bona fide acoustic signatures.

## Handling Unavailable Components
- Speech-to-text transcription (for claim extraction) may be unavailable if an optional local ASR engine such as `faster-whisper` is not installed. Report claim extraction as `Not Applicable` or `Unavailable` rather than fabricating a transcript or lowering authenticity confidence.
- Source image matching does not apply to audio-only evidence and MUST be marked `Not Applicable`.

## Forensic Interpretation Rule
Lossy messaging codecs (Opus, AAC, MP3), telephone bandwidth (8 kHz), or aggressive noise suppression can trigger false positives or borderline raw probabilities on anti-spoofing models. A single borderline raw score without corroborating artifacts warrants `Inconclusive`, whereas clear consensus outside borderline margins supports `Likely Authentic` or `Suspicious`.
