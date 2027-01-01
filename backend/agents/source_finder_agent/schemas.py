"""Pydantic schemas for the Source Finder Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SourceMatchItem(BaseModel):
    reference_id: str
    filename: str
    relative_path: str
    collection: str = "local"
    is_tampered_variant: bool = False
    paired_original: Optional[str] = None
    phash: str
    hamming_distance: int
    similarity: float  # 0.0 to 1.0 derived from 64-bit pHash distance
    indexed_at: Optional[str] = None
    note: str = ""


class SourceFinderResult(BaseModel):
    scope_notice: str = (
        "Source discovery searches ONLY local reference collections "
        "(backend/datasets/source_images/originals/, Coverage/image/, and CoMoFoD/), not the open internet."
    )
    query_phash: Optional[str] = None
    reference_count: int = 0
    collections: List[str] = Field(default_factory=list)
    matches: List[SourceMatchItem] = Field(default_factory=list)
    clip_matches: List[Dict[str, Any]] = Field(default_factory=list)
    top_clip_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    opencv_matches: List[Dict[str, Any]] = Field(default_factory=list)
    clip_threshold: float = 0.78
    phash_max_hamming: int = 12
    explanation: str = ""
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
