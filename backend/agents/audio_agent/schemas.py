"""Pydantic schemas for the Audio Detection Agent."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class AudioChunkScore(BaseModel):
    chunk_index: int
    start_sec: float
    end_sec: float
    real_probability: float
    fake_probability: float
    predicted_label: str


class AudioAnalysisResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    valid_audio: bool
    format_name: str = ""
    original_sample_rate: int = 0
    target_sample_rate: int = 16000
    channels: int = 0
    duration_sec: float = 0.0
    rms_level: float = 0.0
    peak_level: float = 0.0
    waveform_envelope: List[float] = Field(default_factory=list)
    unsupported_condition: bool = False
    condition_note: str = ""
    model_id: str = "FTIMSDeepFake/deepfake-audio-detector"
    model_available: bool = False
    execution_provider: str = "CPUExecutionProvider"
    chunks: List[AudioChunkScore] = Field(default_factory=list)
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
