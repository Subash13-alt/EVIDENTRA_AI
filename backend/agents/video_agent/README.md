# Video Detection Agent (`agents/video_agent`)

Specialist agent for investigating uploaded videos for frame-level facial manipulation and temporal inconsistencies.

## Workflow
1. Inspect video stream properties (`width`, `height`, `fps`, `total_frames`, `duration_sec`) via OpenCV.
2. Sample frames at configurable intervals (`VIDEO_SAMPLE_FPS`, bounded by `VIDEO_MAX_FRAMES`).
3. Record exact frame timestamps and timecodes.
4. Delegate each extracted frame to `ImageDetectionAgent` (`Xicor9/efficientnet-b0-ffpp-c23`).
5. Detect frame-level score divergence, label flips, and face-presence discontinuities.

## Important Methodological Note
The mean of per-frame probabilities is **never** presented as a calibrated video-level authenticity probability. Frame scores are reported individually along with min/max/spread statistics.
