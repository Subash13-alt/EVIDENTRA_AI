# Image Detection Agent (`agents/image_agent`)

Specialist agent for investigating uploaded images for possible facial manipulation and deepfake artifacts.

## Model
- **Repository:** `Xicor9/efficientnet-b0-ffpp-c23`
- **Architecture:** EfficientNet-B0 (`torchvision.models.efficientnet_b0`) with 2-class linear head (`0 -> Real`, `1 -> Fake`).
- **Expected weights path:** `backend/models/image/efficientnet_b0_ffpp_c23.pth`

## Responsibilities
- Validate uploaded image files safely with Pillow.
- Detect frontal face bounding boxes via OpenCV Haar Cascade and crop with context margin.
- Explicitly flag images with no detected face as **outside the model's supported domain** rather than fabricating or misapplying face scores.
- Run inference on GPU (CUDA) when available, otherwise CPU.
- Produce a real input-gradient saliency overlay and face-box artifact when the model runs.
- Report `Model Unavailable` cleanly if weights have not been downloaded yet.
