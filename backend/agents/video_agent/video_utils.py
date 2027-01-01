"""Video validation and metadata probing utilities using OpenCV."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2


def format_timecode(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


def inspect_video_properties(video_path: Path) -> Dict[str, float | int]:
    """Read video resolution, FPS, frame count, and duration via OpenCV."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video file: {video_path.name}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 25.0
        duration = total_frames / fps if total_frames > 0 else 0.0
        if width <= 0 or height <= 0:
            raise ValueError("Video stream has invalid frame dimensions.")
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "duration_sec": round(duration, 3),
        }
    finally:
        cap.release()
