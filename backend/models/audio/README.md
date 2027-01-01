# Audio Detection Model Directory

Expected ONNX model files for **Audio Detection Agent**:

- **Hugging Face Repository:** `FTIMSDeepFake/deepfake-audio-detector`
- **Target Files:**
  - `backend/models/audio/w2v2/w2v2.onnx`
  - `backend/models/audio/w2v2/w2v2.onnx.data` (external ONNX weights; must be in the same folder as `w2v2.onnx`)
- **Architecture:** Fine-tuned `facebook/wav2vec2-xls-r-300m` sequence classifier
- **Input:** `input_values` (`float32`, shape `[batch, samples]` at `16,000 Hz` mono, zero-mean unit-variance normalized)
- **Output:** `logits` (`float32`, shape `[batch, 2]`, `0 -> REAL`, `1 -> FAKE`)

## Download

Run from the repository root:

```powershell
python scripts/download_models.py --audio
```

## Intended Use & Limitations

Trained on **ASVspoof 2019 LA** for research and educational use (non-commercial). Performance can degrade on unseen modern TTS/VC generators, heavy background noise, music, or extreme narrowband/social-media codecs.
