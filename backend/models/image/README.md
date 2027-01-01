# Image Detection Model Directory

Expected model weights for **Image Detection Agent**:

- **Hugging Face Repository:** `Xicor9/efficientnet-b0-ffpp-c23`
- **Target File:** `backend/models/image/efficientnet_b0_ffpp_c23.pth`
- **Architecture:** `torchvision.models.efficientnet_b0` with `classifier[1] = nn.Linear(1280, 2)`
- **Labels:** `0 -> Real`, `1 -> Fake`

## Download

Run from the repository root:

```powershell
python scripts/download_models.py --image
```

## Intended Use & License

Trained on **FaceForensics++ (FF++) C23** compression split for facial manipulation research. Do **not** treat this model as a universal AI-generated image detector for non-face scenes, artwork, or document images. Subject to FaceForensics++ academic/research terms.
