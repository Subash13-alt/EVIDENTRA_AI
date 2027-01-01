"""Pydantic schemas for the Claim Verification RAG Agent."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class RetrievedEvidenceItem(BaseModel):
    doc_id: str
    title: str
    source: str
    url: Optional[str] = None
    excerpt: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    combined_score: float = 0.0
    stance: str = "context"  # supports | contradicts | context (grounded heuristic or NLI/LLM)


class ClaimAnalysisResult(BaseModel):
    original_claim: str
    normalized_claim: str
    claim_source: str = "none"  # manual | document_pdf_text | document_docx_text | image_ocr | audio_stt | video_stt | none
    detected_script: str = "Latin/English"
    knowledge_base_ready: bool = False
    indexed_document_count: int = 0
    retrieved_evidence: List[RetrievedEvidenceItem] = Field(default_factory=list)
    llm_interpretation: Optional[str] = None
    llm_model_used: Optional[str] = None
    stance_summary: str = "Insufficient Evidence"
    explanation: str = ""
    extraction_notes: List[str] = Field(default_factory=list)
    unavailable_checks: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
