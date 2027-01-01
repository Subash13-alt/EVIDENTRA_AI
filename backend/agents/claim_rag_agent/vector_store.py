"""FAISS CPU vector store for local knowledge-base retrieval."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


class FaissVectorStore:
    """Manages persistent FAISS CPU index and aligned document metadata."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.index_file = index_dir / "index.faiss"
        self.meta_file = index_dir / "docstore.json"

    def is_ready(self) -> bool:
        return self.index_file.is_file() and self.meta_file.is_file()

    def build_and_save(self, embeddings: np.ndarray, documents: List[Dict[str, Any]]) -> None:
        import faiss

        if len(documents) == 0 or embeddings.size == 0:
            raise ValueError("Cannot build FAISS index with zero documents.")
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_file))
        self.meta_file.write_text(json.dumps(documents, indent=2, ensure_ascii=False), encoding="utf-8")

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not self.is_ready():
            return []
        import faiss

        index = faiss.read_index(str(self.index_file))
        docs = json.loads(self.meta_file.read_text(encoding="utf-8"))
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != index.d:
            raise ValueError(f"Embedding dimension mismatch: query {q.shape[1]} vs index {index.d}")
        k = min(top_k, len(docs))
        if k <= 0:
            return []
        scores, indices = index.search(q, k)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= int(idx) < len(docs):
                results.append((docs[int(idx)], float(score)))
        return results
