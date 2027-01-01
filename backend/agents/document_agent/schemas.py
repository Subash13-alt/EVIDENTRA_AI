"""Pydantic schemas for Document Forensics Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentAuthenticityAssessment(BaseModel):
    """Structured mandatory section: DOCUMENT AUTHENTICITY ASSESSMENT."""

    section_title: str = "DOCUMENT AUTHENTICITY ASSESSMENT"
    document_name: str
    document_format: str
    classification: str  # "LIKELY AUTHENTIC" | "SUSPICIOUS" | "INCONCLUSIVE"
    evidence_strength: str  # "Strong" | "Moderate" | "Limited" | "Insufficient"
    main_findings: List[str] = Field(default_factory=list)
    suspicious_indicators: List[str] = Field(default_factory=list)
    checks_passed: List[str] = Field(default_factory=list)
    checks_failed_or_unavailable: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    explanation: str


class AIGeneratedContentAssessment(BaseModel):
    """Separate mandatory section: AI-GENERATED CONTENT ASSESSMENT."""

    section_title: str = "AI-GENERATED CONTENT ASSESSMENT"
    status: str  # "COMPLETED" | "INSUFFICIENT_TEXT" | "UNAVAILABLE" | "ERROR"
    assessment: str  # "Likely AI-generated" | "Likely Human-written" | "Inconclusive" | "Detector unavailable"
    model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    model_available: bool = False
    execution_device: Optional[str] = None
    predicted_label: Optional[str] = None  # Raw model class ("ChatGPT" | "Human" | None)
    raw_ai_score: Optional[float] = None  # Mean raw softmax score for AI class (uncalibrated!)
    raw_human_score: Optional[float] = None
    score_calibrated: bool = False
    chunks_analyzed: int = 0
    total_chunks: int = 0
    analyzed_tokens: int = 0
    total_tokens: int = 0
    text_coverage_ratio: Optional[float] = None
    text_coverage_percent: Optional[float] = None
    chunk_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    supporting_findings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    explanation: str
    error: Optional[str] = None


class DocumentAnalysisResult(BaseModel):
    """Full structured details stored in AgentResultRecord.details."""

    file_name: str
    document_format: str
    file_size_bytes: int
    sha256_hash: str
    extracted_text_status: str  # "EXTRACTED" | "PARTIAL" | "SCANNED_NO_TEXT" | "EMPTY" | "FAILED" | "NOT_APPLICABLE"
    extracted_char_count: int = 0
    extracted_word_count: int = 0
    text_excerpt: str = ""
    page_count: Optional[int] = None
    metadata_findings: Dict[str, Any] = Field(default_factory=dict)
    pdf_findings: Optional[Dict[str, Any]] = None
    docx_findings: Optional[Dict[str, Any]] = None
    ocr_findings: Optional[Dict[str, Any]] = None
    image_forensics: Optional[Dict[str, Any]] = None
    signature_status: str = "UNKNOWN"
    c2pa_status: str = "MISSING"
    c2pa_details: Dict[str, Any] = Field(default_factory=dict)
    suspicious_indicators: List[Dict[str, Any]] = Field(default_factory=list)
    benign_observations: List[str] = Field(default_factory=list)
    classification: str = "INCONCLUSIVE"
    authenticity_assessment: DocumentAuthenticityAssessment
    ai_content_assessment: Optional[AIGeneratedContentAssessment] = None
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
