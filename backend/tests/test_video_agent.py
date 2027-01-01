"""Unit tests for Video Detection Agent."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from agents.video_agent.video_agent import VideoDetectionAgent
from app.config import Settings
from app.schemas import ExecutionStatus


def _write_synthetic_avi(path: Path, frames: int = 10, fps: float = 5.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    for i in range(frames):
        frame = np.full((120, 160, 3), fill_value=(i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_video_agent_extracts_frames_and_reports_missing_model(tmp_path: Path):
    vid_path = tmp_path / "sample.avi"
    _write_synthetic_avi(vid_path)
    assert vid_path.is_file()

    settings = Settings(DATABASE_PATH=str(tmp_path / "test.db"))
    agent = VideoDetectionAgent(settings)
    agent.image_agent.detector.weights_path = tmp_path / "no_model.pth"

    res = agent.analyze_video(vid_path, investigation_id="TEST-VID")
    assert res.execution_status == ExecutionStatus.MODEL_UNAVAILABLE
    assert res.score is None
    assert res.details["sampled_count"] >= 1
    assert len(res.details["frames"]) >= 1
    assert res.details["frames"][0]["timecode"] == "00:00.00"
