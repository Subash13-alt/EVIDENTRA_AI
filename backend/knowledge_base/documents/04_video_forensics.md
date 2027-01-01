# Video Forensics Fundamentals

**Type:** Internally authored forensic reference guidance.

Video forensics inspects temporal consistency, facial integrity, container metadata, and whole-video synthesis signals across sampled frames rather than treating a video as one static image.

## Efficient Processing Workflow
1. Inspect container metadata (duration, resolution, FPS, codec) prior to inference.
2. Sample frames adaptively (fewer FPS for long videos) to avoid exhausting local RAM/VRAM while capturing beginning, middle, and end segments.
3. Run face-based temporal models (e.g., FTIMSDeepFake EfficientNet-B4 + Bi-LSTM) only when frontal faces are detected.
4. Keep whole-video AI-generation detection separate from face-swap detection and frame saliency inspection.

## Screen Recordings & Transcoding
Standard desktop resolutions (e.g., 1280×720 or 1920×1080 at 30/60 fps), re-encoding via FFmpeg/Lavf, and messaging-app compression are normal workflows and must NEVER be treated as proof of manipulation by themselves.
