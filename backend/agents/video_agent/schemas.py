"""Pydantic schemas for the Video Detection Agent."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class FrameAnalysisItem(BaseModel):
    frame_index: int
    timestamp_sec: float
    timecode: str
    faces_detected: int = 0
    outside_domain: bool = False
    fake_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    status: str = "Pending"
    thumbnail_url: Optional[str] = None
    saliency_url: Optional[str] = None
    note: str = ""


class VideoAnalysisResult(BaseModel):
    valid_video: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    duration_sec: float = 0.0
    sampled_count: int = 0
    sample_fps: float = 1.0
    frames: List[FrameAnalysisItem] = Field(default_factory=list)
    inconsistencies_detected: bool = False
    inconsistency_reasons: List[str] = Field(default_factory=list)
    frame_score_min: Optional[float] = None
    frame_score_max: Optional[float] = None
    frame_score_std: Optional[float] = None
    frame_score_mean_uncalibrated: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
