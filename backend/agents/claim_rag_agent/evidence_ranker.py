"""Hybrid ranker fusing FAISS dense similarity and BM25 lexical relevance."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from agents.claim_rag_agent.schemas import RetrievedEvidenceItem


def fuse_evidence_results(
    bm25_hits: List[Tuple[Dict[str, Any], float]],
    vector_hits: List[Tuple[Dict[str, Any], float]],
    top_k: int = 5,
) -> List[RetrievedEvidenceItem]:
    """Merge and rank retrieved passages using min-max normalized reciprocal/weighted fusion."""
    merged: Dict[str, Dict[str, Any]] = {}

    max_bm25 = max((s for _, s in bm25_hits), default=1.0) or 1.0
    for doc, score in bm25_hits:
        doc_id = str(doc.get("id") or doc.get("title") or hash(doc.get("text", "")))
        entry = merged.setdefault(doc_id, {"doc": doc, "bm25": 0.0, "vec": 0.0})
        entry["bm25"] = max(entry["bm25"], score / max_bm25)

    for doc, score in vector_hits:
        doc_id = str(doc.get("id") or doc.get("title") or hash(doc.get("text", "")))
        entry = merged.setdefault(doc_id, {"doc": doc, "bm25": 0.0, "vec": 0.0})
        # Cosine similarity from normalized vectors is in [-1, 1]; clamp to [0, 1]
        entry["vec"] = max(entry["vec"], max(0.0, min(1.0, score)))

    ranked: List[RetrievedEvidenceItem] = []
    for doc_id, item in merged.items():
        doc = item["doc"]
        bm25_norm = float(item["bm25"])
        vec_norm = float(item["vec"])
        combined = round(0.45 * bm25_norm + 0.55 * vec_norm if vector_hits else bm25_norm, 4)
        excerpt = str(doc.get("text", ""))[:420]
        ranked.append(
            RetrievedEvidenceItem(
                doc_id=doc_id,
                title=str(doc.get("title") or doc_id),
                source=str(doc.get("source") or "Local Knowledge Base"),
                url=doc.get("url"),
                excerpt=excerpt,
                bm25_score=round(bm25_norm, 4),
                vector_score=round(vec_norm, 4),
                combined_score=combined,
                stance=str(doc.get("label") or "context"),
            )
        )

    ranked.sort(key=lambda r: r.combined_score, reverse=True)
    return ranked[:top_k]
