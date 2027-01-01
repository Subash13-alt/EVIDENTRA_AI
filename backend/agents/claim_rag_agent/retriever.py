"""Knowledge-base document loader and hybrid retriever (FAISS + BM25)."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents.claim_rag_agent.bm25_search import BM25IndexStore
from agents.claim_rag_agent.embeddings import OllamaEmbedder
from agents.claim_rag_agent.evidence_ranker import fuse_evidence_results
from agents.claim_rag_agent.schemas import RetrievedEvidenceItem
from agents.claim_rag_agent.vector_store import FaissVectorStore
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


def load_kb_documents(documents_dir: Path) -> List[Dict[str, Any]]:
    """Load user-supplied local fact-check / reference documents from knowledge_base/documents/."""
    docs: List[Dict[str, Any]] = []
    if not documents_dir.exists():
        return docs

    for path in sorted(documents_dir.rglob("*")):
        if not path.is_file() or path.name.lower() == "readme.md":
            continue
        ext = path.suffix.lower()
        try:
            if ext in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    docs.append(
                        {
                            "id": path.stem,
                            "title": path.name,
                            "source": f"knowledge_base/documents/{path.name}",
                            "text": text,
                        }
                    )
            elif ext == ".jsonl":
                for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = row.get("text") or row.get("claim") or row.get("evidence") or json.dumps(row)
                    docs.append(
                        {
                            "id": str(row.get("id") or f"{path.stem}_{idx}"),
                            "title": str(row.get("title") or path.name),
                            "source": str(row.get("source") or f"knowledge_base/documents/{path.name}"),
                            "url": row.get("url"),
                            "label": row.get("label") or "context",
                            "text": str(text),
                        }
                    )
            elif ext == ".json":
                payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                items = payload if isinstance(payload, list) else [payload]
                for idx, row in enumerate(items):
                    if isinstance(row, dict):
                        text = row.get("text") or row.get("claim") or row.get("evidence") or json.dumps(row)
                        docs.append(
                            {
                                "id": str(row.get("id") or f"{path.stem}_{idx}"),
                                "title": str(row.get("title") or path.name),
                                "source": str(row.get("source") or f"knowledge_base/documents/{path.name}"),
                                "url": row.get("url"),
                                "label": row.get("label") or "context",
                                "text": str(text),
                            }
                        )
            elif ext == ".csv":
                with path.open("r", encoding="utf-8", errors="replace") as f:
                    for idx, row in enumerate(csv.DictReader(f)):
                        text = row.get("text") or row.get("claim") or row.get("evidence") or " ".join(row.values())
                        docs.append(
                            {
                                "id": str(row.get("id") or f"{path.stem}_{idx}"),
                                "title": str(row.get("title") or path.name),
                                "source": str(row.get("source") or f"knowledge_base/documents/{path.name}"),
                                "url": row.get("url"),
                                "label": row.get("label") or "context",
                                "text": str(text),
                            }
                        )
        except Exception as exc:
            logger.warning("Failed reading knowledge base document %s: %s", path, exc)
    return docs


class HybridRetriever:
    """Combines BM25 lexical search and FAISS dense search over local knowledge-base documents."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.kb_dir = self.settings.knowledge_base_dir
        self.faiss_store = FaissVectorStore(self.kb_dir / "faiss_index")
        self.bm25_store = BM25IndexStore(self.kb_dir / "bm25_index")
        self.embedder = OllamaEmbedder(self.settings)

    def count_indexed_docs(self) -> int:
        if self.bm25_store.meta_file.is_file():
            try:
                return len(json.loads(self.bm25_store.meta_file.read_text(encoding="utf-8")))
            except Exception:
                pass
        return len(load_kb_documents(self.kb_dir / "documents"))

    def retrieve(self, query: str, top_k: int = 5) -> Tuple[bool, List[RetrievedEvidenceItem], List[str]]:
        """Retrieve relevant passages from local indexes.

        Returns (kb_available, ranked_items, warnings).
        """
        warnings: List[str] = []
        bm25_ready = self.bm25_store.is_ready()
        faiss_ready = self.faiss_store.is_ready()

        if not bm25_ready and not faiss_ready:
            docs = load_kb_documents(self.kb_dir / "documents")
            if not docs:
                return False, [], [
                    "Local knowledge base is empty. Add documents to backend/knowledge_base/documents/ "
                    "and run scripts/build_knowledge_base.py."
                ]
            # Build BM25 in-place for raw documents if present
            self.bm25_store.build_and_save(docs)
            bm25_ready = True
            warnings.append("FAISS index not yet built; built BM25 keyword index from knowledge_base/documents/.")

        bm25_hits = self.bm25_store.search(query, top_k=top_k) if bm25_ready else []
        vector_hits = []
        if faiss_ready:
            try:
                q_vec = self.embedder.embed_query(query)
                vector_hits = self.faiss_store.search(q_vec, top_k=top_k)
            except Exception as exc:
                warnings.append(f"Dense vector search skipped (Ollama embedding unavailable: {exc}); using BM25 results only.")

        ranked = fuse_evidence_results(bm25_hits, vector_hits, top_k=top_k)
        return True, ranked, warnings
