"""Pydantic schemas for the Image Detection Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class FaceBox(BaseModel):
    x: int
    y: int
    w: int
    h: int
    confidence: Optional[float] = None


class ImageInferenceOutput(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    available: bool
    real_probability: Optional[float] = None
    fake_probability: Optional[float] = None
    predicted_label: Optional[str] = None
    device: str = "cpu"
    overlay_path: Optional[str] = None
    error: Optional[str] = None


class ImageAnalysisResult(BaseModel):
    valid_image: bool
    width: int = 0
    height: int = 0
    color_mode: str = ""
    file_format: str = ""
    faces_detected: int = 0
    face_boxes: List[FaceBox] = Field(default_factory=list)
    outside_supported_domain: bool = False
    domain_note: str = ""
    inference: Optional[ImageInferenceOutput] = None
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    metadata_saved: Dict[str, Any] = Field(default_factory=dict)
