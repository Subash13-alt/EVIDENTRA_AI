"""Pydantic schemas for the Metadata Analysis Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MetadataAnalysisResult(BaseModel):
    file_name: str
    file_size_bytes: int
    sha256_hash: str
    mime_guess: str = ""
    magic_signature_valid: bool = True
    exif_source: str = "none"
    exif_fields: Dict[str, Any] = Field(default_factory=dict)
    media_container: Dict[str, Any] = Field(default_factory=dict)
    timestamps: Dict[str, str] = Field(default_factory=dict)
    device_make_model: str = "UNKNOWN"
    software_tag: str = "UNKNOWN"
    c2pa_status: str = "UNKNOWN"
    c2pa_details: Dict[str, Any] = Field(default_factory=dict)
    missing_fields: List[str] = Field(default_factory=list)
    benign_observations: List[str] = Field(default_factory=list)
    suspicious_inconsistencies: List[str] = Field(default_factory=list)
    metadata_anomalies: List[str] = Field(default_factory=list)
    unavailable_checks: List[str] = Field(default_factory=list)
    explanation: str = ""
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
