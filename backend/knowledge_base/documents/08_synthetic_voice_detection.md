# Synthetic Voice and Audio Deepfake Detection

## Overview
Modern voice cloning and text-to-speech (TTS) systems synthesize convincing speech using neural acoustic models and neural vocoders. Detection relies on subtle phase, spectral, and prosodic traces.

## Model Characteristics (Wav2Vec2-XLS-R / ASVspoof)
- Pretrained self-supervised speech encoders fine-tuned on ASVspoof-style corpora distinguish bona fide microphone speech from TTS and voice-conversion (VC) attacks.
- Raw model logits or softmax probabilities are uncalibrated outside the training distribution unless validated on a representative calibration set.
- Scores near the decision midpoint (e.g., ~0.40–0.65 raw fake probability depending on model threshold) indicate uncertainty rather than conclusive proof of cloning.

## Common Failure Modes and Domain Shift
- **Microphone and codec shift:** Laptop microphones, Bluetooth headsets, VoIP compression, and room echo differ from clean studio recordings.
- **Non-speech or music:** Silence, heavy background music, or overlapping speakers degrade speech-only anti-spoofing detectors and should be flagged clearly.
- **Short clips:** Recordings under ~2 seconds provide minimal acoustic context; note duration limitations in the report.

## Reporting Guidance
- Report raw probability alongside the predicted label and threshold policy.
- Never claim speaker identity verification unless a dedicated speaker verification module was actually run.
- Clearly note when optional ASR transcription is unavailable, and do not count unavailable transcription as a failed audio detector.
