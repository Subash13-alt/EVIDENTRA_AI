# Audio Detection Agent (`agents/audio_agent`)

Specialist agent for detecting synthetic speech, voice cloning, and audio deepfakes.

## Model & Exact Inference Contract
- **Repository:** `FTIMSDeepFake/deepfake-audio-detector`
- **Model File:** `backend/models/audio/w2v2/w2v2.onnx` (+ `w2v2.onnx.data` external weights)
- **Architecture:** `facebook/wav2vec2-xls-r-300m` fine-tuned sequence classifier
- **Sample Rate:** `16,000 Hz`, mono
- **Preprocessing:** Zero-mean, unit-variance normalization per chunk (`input_values` float32)
- **Output:** `logits` (`[batch, 2]`), mapped as `0 -> REAL`, `1 -> FAKE`
- **Runtime:** ONNX Runtime (`CUDAExecutionProvider` if available, else `CPUExecutionProvider`)
