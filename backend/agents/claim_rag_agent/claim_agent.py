"""Claim Verification RAG Agent coordinator (Agent 4).

1. Extracts individual verifiable claims first (via Ollama or deterministic sentence split fallback).
2. Retrieves supporting/contradicting passages via hybrid BM25 + FAISS (nomic-embed-text).
3. Verifies citations strictly against retrieved doc_ids (rejects fabricated citations!).
4. Uses standard outcomes: SUPPORTS | REFUTES | NOT ENOUGH EVIDENCE.
5. Never treats a fake/real dataset label as proof of an unrelated claim.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional

from agents.claim_rag_agent.retriever import HybridRetriever
from agents.claim_rag_agent.schemas import ClaimAnalysisResult
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso
from services.ollama_service import OllamaService


def normalize_claim_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_individual_claims(
    text: str,
    ollama: Optional[OllamaService] = None,
    model: str = "qwen3.5:4b",
    allow_empty: bool = False,
) -> List[str]:
    """Split a paragraph/submission or extracted document/transcript into verifiable atomic claims."""
    cleaned = normalize_claim_text(text)
    if not cleaned:
        return []
    # Truncate very long extracted documents for LLM claim extraction while keeping head context
    snippet = cleaned[:4000]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", snippet) if len(s.strip()) >= 12]
    if not allow_empty and len(sentences) <= 1:
        return [cleaned[:500]]
    if ollama is not None:
        try:
            prompt = (
                "Extract individual verifiable factual claims from the text below. "
                "Ignore headings, boilerplate, disclaimers, and opinions. "
                "If the text contains no concrete verifiable factual claims, return {\"claims\": []}. "
                "Return strictly JSON: {\"claims\": [\"claim 1\", ...]}. "
                "Keep each claim self-contained and concise. Max 5 claims.\n\n"
                f"TEXT:\n{snippet}"
            )
            parsed = ollama.generate_json(prompt=prompt, model=model)
            claims = parsed.get("claims")
            if isinstance(claims, list):
                valid = [normalize_claim_text(str(c)) for c in claims if len(str(c).strip()) >= 10]
                if valid or allow_empty:
                    return valid[:5]
        except Exception:
            pass
    if allow_empty:
        # Deterministic fallback for extracted text: select up to 3 informative sentences (>= 25 chars)
        factual = [s for s in sentences if len(s) >= 25 and any(ch.isalpha() for ch in s)]
        return factual[:3]
    return sentences[:5] if sentences else [cleaned[:500]]


def detect_script(text: str) -> str:
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_tamil = bool(re.search(r"[\u0B80-\u0BFF]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    scripts = []
    if has_devanagari:
        scripts.append("Devanagari/Hindi")
    if has_tamil:
        scripts.append("Tamil")
    if has_latin:
        scripts.append("Latin/English")
    if len(scripts) > 1:
        return "Code-Mixed (" + " + ".join(scripts) + ")"
    return scripts[0] if scripts else "Unknown"


def _normalize_outcome(raw_stance: str) -> str:
    low = (raw_stance or "").strip().lower()
    if low.startswith("support"):
        return "SUPPORTS"
    if low.startswith("refut") or low.startswith("contradict"):
        return "REFUTES"
    return "NOT ENOUGH EVIDENCE"


class ClaimVerificationAgent:
    """Specialist Agent 4: Grounded local RAG claim verification via BM25 + FAISS + Ollama."""

    agent_id = "claim"
    agent_name = "Claim Verification"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.retriever = HybridRetriever(self.settings)
        self.ollama = OllamaService(self.settings)

    def verify_claim(
        self,
        claim_text: str,
        investigation_id: str = "standalone",
        extracted_text: str = "",
        content_source: str = "none",
        extraction_notes: Optional[List[str]] = None,
        unavailable_checks: Optional[List[str]] = None,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        ext_notes = list(extraction_notes or [])
        unavail = list(unavailable_checks or [])

        limitations = [
            "Claim verification searches ONLY the locally indexed knowledge base (backend/knowledge_base/).",
            "It never invents evidence, URLs, or citations outside retrieved local documents.",
            "Outcomes are strictly SUPPORTS, REFUTES, or NOT ENOUGH EVIDENCE. Dataset labels alone are NOT treated as proof of unrelated claims.",
        ]

        manual_norm = normalize_claim_text(claim_text)
        extracted_norm = normalize_claim_text(extracted_text)

        if manual_norm:
            active_text = manual_norm
            claim_source = "manual"
            is_auto_extracted = False
            if extracted_norm:
                ext_notes.append(f"Manual claim prioritized; additional text was also detected via {content_source}.")
        elif extracted_norm:
            active_text = extracted_norm
            claim_source = content_source or "media_extracted"
            is_auto_extracted = True
        else:
            explanation = "Claim Verification is Not Applicable because no factual claim was provided or extracted."
            if ext_notes:
                explanation += f" ({ext_notes[0]})"
            elif unavail:
                explanation += f" ({unavail[0]})"
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NOT_APPLICABLE",
                summary=explanation,
                warnings=[],
                limitations=limitations,
                details=ClaimAnalysisResult(
                    original_claim="",
                    normalized_claim="",
                    claim_source="none",
                    detected_script="None",
                    stance_summary="Not Applicable",
                    explanation=explanation,
                    extraction_notes=ext_notes,
                    unavailable_checks=unavail,
                    warnings=[],
                    limitations=limitations,
                ).model_dump(),
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        script = detect_script(active_text)
        atomic_claims = extract_individual_claims(
            active_text,
            ollama=self.ollama,
            model=self.settings.ollama_lead_model,
            allow_empty=is_auto_extracted,
        )
        if not atomic_claims:
            if is_auto_extracted:
                explanation = (
                    f"Claim Verification is Not Applicable because text extracted via {claim_source} "
                    "did not contain concrete, verifiable factual claims."
                )
                return AgentResultRecord(
                    investigation_id=investigation_id,
                    agent_id=self.agent_id,
                    agent_name=self.agent_name,
                    execution_status=ExecutionStatus.NOT_APPLICABLE,
                    applicable=False,
                    finding_status=FindingSeverity.INCONCLUSIVE,
                    score=None,
                    predicted_class="NOT_APPLICABLE",
                    summary=explanation,
                    warnings=unavail,
                    limitations=limitations,
                    details=ClaimAnalysisResult(
                        original_claim=claim_text or active_text[:400],
                        normalized_claim=active_text[:400],
                        claim_source=claim_source,
                        detected_script=script,
                        stance_summary="Not Applicable",
                        explanation=explanation,
                        extraction_notes=ext_notes,
                        unavailable_checks=unavail,
                        warnings=unavail,
                        limitations=limitations,
                    ).model_dump(),
                    started_at=started,
                    completed_at=utc_now_iso(),
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )
            atomic_claims = [active_text[:500]]

        # Probe KB readiness using first claim
        kb_ready, first_hits, warnings = self.retriever.retrieve(atomic_claims[0], top_k=5)
        warnings = list(unavail) + warnings
        doc_count = self.retriever.count_indexed_docs()

        if not kb_ready:
            explanation = (
                f"Extracted {len(atomic_claims)} claim(s) from {claim_source}, but the local knowledge base is empty "
                "(0 indexed documents). Run scripts/build_knowledge_base.py to ingest verified local documents."
            )
            analysis = ClaimAnalysisResult(
                original_claim=claim_text or active_text[:500],
                normalized_claim=active_text[:500],
                claim_source=claim_source,
                detected_script=script,
                knowledge_base_ready=False,
                indexed_document_count=0,
                retrieved_evidence=[],
                llm_interpretation=None,
                stance_summary="NOT ENOUGH EVIDENCE (Knowledge base empty)",
                explanation=explanation,
                extraction_notes=ext_notes,
                unavailable_checks=unavail,
                warnings=warnings,
                limitations=limitations,
            )
            d = analysis.model_dump()
            d["extracted_claims"] = atomic_claims
            d["claim_results"] = []
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.DATASET_MISSING,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NOT ENOUGH EVIDENCE",
                summary=explanation,
                models_used=[
                    {"model": self.settings.ollama_embed_model, "status": "Skipped (Knowledge Base Empty)"},
                    {"model": self.settings.ollama_lead_model, "status": "Skipped (No Retrieved Evidence)"},
                ],
                details=d,
                warnings=warnings,
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        all_hits = []
        seen_ids = set()
        claim_results: List[Dict[str, Any]] = []
        llm_model_used: Optional[str] = None

        for idx, sub_claim in enumerate(atomic_claims):
            if idx == 0:
                hits = first_hits
            else:
                _, hits, w2 = self.retriever.retrieve(sub_claim, top_k=5)
                warnings.extend(w2)

            for h in hits:
                if h.doc_id not in seen_ids:
                    seen_ids.add(h.doc_id)
                    all_hits.append(h)

            if not hits:
                claim_results.append(
                    {
                        "claim": sub_claim,
                        "outcome": "NOT ENOUGH EVIDENCE",
                        "interpretation": "No matching passages found in local knowledge base.",
                        "citations": [],
                    }
                )
                continue

            valid_doc_ids = {h.doc_id for h in hits}
            evidence_block = [
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "source": h.source,
                    "excerpt": h.excerpt,
                    "score": h.combined_score,
                    "dataset_label_note": h.stance,
                }
                for h in hits
            ]

            outcome = "NOT ENOUGH EVIDENCE"
            interp = ""
            cited_ids: List[str] = []
            try:
                prompt = (
                    "You are a digital forensics fact-checking verifier. "
                    "Evaluate the CLAIM using ONLY the RETRIEVED EVIDENCE below.\n"
                    "RULES:\n"
                    "1. Output strictly one outcome: \"SUPPORTS\", \"REFUTES\", or \"NOT ENOUGH EVIDENCE\".\n"
                    "2. NEVER invent facts, URLs, titles, or doc_id values.\n"
                    "3. Do NOT treat dataset_label_note alone as proof unless the excerpt text itself addresses the claim.\n"
                    "4. If the evidence does not directly address the claim, return \"NOT ENOUGH EVIDENCE\".\n\n"
                    f"CLAIM: {sub_claim}\n\n"
                    f"RETRIEVED EVIDENCE (JSON):\n{json.dumps(evidence_block, ensure_ascii=False, indent=2)}\n\n"
                    'Respond strictly as JSON: {"outcome": "SUPPORTS|REFUTES|NOT ENOUGH EVIDENCE", '
                    '"citations": ["doc_id_1"], "interpretation": "2 concise evidence-grounded sentences."}'
                )
                parsed = self.ollama.generate_json(prompt=prompt, model=self.settings.ollama_lead_model)
                outcome = _normalize_outcome(str(parsed.get("outcome") or parsed.get("stance") or ""))
                interp = str(parsed.get("interpretation") or "").strip()
                raw_cites = parsed.get("citations") or []
                if isinstance(raw_cites, list):
                    # Reject any fabricated citations not in retrieved doc_ids!
                    for cid in raw_cites:
                        cs = str(cid).strip()
                        if cs in valid_doc_ids:
                            cited_ids.append(cs)
                        elif cs:
                            warnings.append(f"Rejected unverified LLM citation '{cs}' (not in retrieved evidence).")
                if outcome in {"SUPPORTS", "REFUTES"} and not cited_ids:
                    # Downgrade unsupported verdict to NOT ENOUGH EVIDENCE!
                    warnings.append(f"Downgraded '{outcome}' for claim to NOT ENOUGH EVIDENCE because no retrieved doc_id was cited.")
                    outcome = "NOT ENOUGH EVIDENCE"
                llm_model_used = self.settings.ollama_lead_model
            except Exception as exc:
                warnings.append(f"Ollama LLM reasoning unavailable ({exc}); returning retrieved passages only.")
                interp = "LLM verification unavailable; raw retrieved passages provided for manual inspection."

            claim_results.append(
                {
                    "claim": sub_claim,
                    "outcome": outcome,
                    "interpretation": interp,
                    "citations": cited_ids,
                }
            )

        outcomes = [cr["outcome"] for cr in claim_results]
        if any(o == "REFUTES" for o in outcomes) and not any(o == "SUPPORTS" for o in outcomes):
            overall_outcome = "REFUTES"
            finding_status = FindingSeverity.SUSPICIOUS
        elif all(o == "SUPPORTS" for o in outcomes) and outcomes:
            overall_outcome = "SUPPORTS"
            finding_status = FindingSeverity.VERIFIED
        elif any(o == "REFUTES" for o in outcomes) and any(o == "SUPPORTS" for o in outcomes):
            overall_outcome = "MIXED (SUPPORTS & REFUTES)"
            finding_status = FindingSeverity.INCONCLUSIVE
        else:
            overall_outcome = "NOT ENOUGH EVIDENCE"
            finding_status = FindingSeverity.INCONCLUSIVE

        combined_interp = " | ".join(
            f"[{cr['outcome']}] {cr['claim'][:80]} — {cr['interpretation']}"
            for cr in claim_results
            if cr.get("interpretation")
        ) or None

        cited_total = sum(len(cr.get("citations") or []) for cr in claim_results)
        if overall_outcome == "SUPPORTS":
            explanation = (
                f"Claim Verification returned SUPPORTS for {len(atomic_claims)} claim(s) sourced from {claim_source}. "
                f"Hybrid BM25 + FAISS retrieval checked {doc_count} local KB document(s) and found {cited_total} verified citation(s) supporting the claims."
            )
        elif overall_outcome == "REFUTES":
            explanation = (
                f"Claim Verification returned REFUTES for claim(s) sourced from {claim_source}. "
                f"Hybrid retrieval over {doc_count} local KB document(s) returned {cited_total} verified citation(s) contradicting the claim(s)."
            )
        elif overall_outcome == "MIXED (SUPPORTS & REFUTES)":
            explanation = (
                f"Claim Verification returned MIXED results across {len(atomic_claims)} claim(s) from {claim_source}: "
                f"some claims were supported and others were refuted by passages in the {doc_count}-document local knowledge base."
            )
        else:
            llm_note = "" if llm_model_used else " (local Ollama reasoning was unavailable; retrieved passages are listed for review)"
            explanation = (
                f"Claim Verification returned NOT ENOUGH EVIDENCE for {len(atomic_claims)} claim(s) from {claim_source}. "
                f"Retrieved {len(all_hits)} passage(s) from {doc_count} local KB document(s), but they did not provide sufficient direct proof to support or refute the claim(s){llm_note}."
            )

        analysis = ClaimAnalysisResult(
            original_claim=claim_text or active_text[:500],
            normalized_claim=active_text[:500],
            claim_source=claim_source,
            detected_script=script,
            knowledge_base_ready=True,
            indexed_document_count=doc_count,
            retrieved_evidence=all_hits[:8],
            llm_interpretation=combined_interp,
            llm_model_used=llm_model_used,
            stance_summary=overall_outcome,
            explanation=explanation,
            extraction_notes=ext_notes,
            unavailable_checks=unavail,
            warnings=warnings,
            limitations=limitations,
        )
        details = analysis.model_dump()
        details["extracted_claims"] = atomic_claims
        details["claim_results"] = claim_results

        evidence_out = [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "source": h.source,
                "combined_score": h.combined_score,
                "excerpt": h.excerpt,
            }
            for h in all_hits[:5]
        ]

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding_status,
            score=None,
            predicted_class=overall_outcome,
            summary=explanation,
            evidence=evidence_out,
            models_used=[
                {"model": "BM25 + FAISS (nomic-embed-text)", "status": "Executed", "detail": f"Retrieved {len(all_hits)} passages from {doc_count} docs"},
                {
                    "model": self.settings.ollama_lead_model,
                    "status": "Executed" if llm_model_used else "Model Unavailable",
                    "detail": overall_outcome,
                },
            ],
            details=details,
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
