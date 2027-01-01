"""Configurable OpenCV frame extraction with exact timestamps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2

from agents.video_agent.video_utils import format_timecode


@dataclass
class ExtractedFrame:
    frame_index: int
    timestamp_sec: float
    timecode: str
    image_path: Path


def extract_sampled_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float = 1.0,
    max_frames: int = 16,
) -> List[ExtractedFrame]:
    """Sample frames evenly at configurable FPS intervals up to max_frames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for frame extraction: {video_path.name}")

    extracted: List[ExtractedFrame] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(native_fps / max(0.1, sample_fps))))

        if total_frames > 0 and (total_frames / step) > max_frames:
            step = max(1, total_frames // max_frames)

        frame_idx = 0
        saved = 0
        while saved < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                ts = round(frame_idx / native_fps, 3)
                tc = format_timecode(ts)
                out_file = output_dir / f"frame_{saved:03d}_{frame_idx}.png"
                cv2.imwrite(str(out_file), frame_bgr)
                extracted.append(
                    ExtractedFrame(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        timecode=tc,
                        image_path=out_file,
                    )
                )
                saved += 1
            frame_idx += 1
    finally:
        cap.release()

    return extracted
