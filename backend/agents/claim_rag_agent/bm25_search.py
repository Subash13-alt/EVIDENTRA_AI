"""BM25 keyword retrieval over local knowledge-base documents."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25IndexStore:
    """Manages persistent BM25 keyword index and tokenized corpus."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.pkl_file = index_dir / "bm25.pkl"
        self.meta_file = index_dir / "documents.json"

    def is_ready(self) -> bool:
        return self.pkl_file.is_file() and self.meta_file.is_file()

    def build_and_save(self, documents: List[Dict[str, Any]]) -> None:
        from rank_bm25 import BM25Okapi

        if not documents:
            raise ValueError("Cannot build BM25 index with zero documents.")
        corpus_tokens = [
            tokenize_text(f"{d.get('title', '')} {d.get('text', '')}")
            for d in documents
        ]
        bm25 = BM25Okapi(corpus_tokens)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self.pkl_file.open("wb") as f:
            pickle.dump(bm25, f)
        self.meta_file.write_text(json.dumps(documents, indent=2, ensure_ascii=False), encoding="utf-8")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not self.is_ready():
            return []
        with self.pkl_file.open("rb") as f:
            bm25 = pickle.load(f)
        docs = json.loads(self.meta_file.read_text(encoding="utf-8"))
        q_tokens = tokenize_text(query)
        if not q_tokens:
            return []
        scores = bm25.get_scores(q_tokens)
        q_set = set(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx in ranked_indices:
            sc = float(scores[idx])
            if sc > 0:
                results.append((docs[idx], sc))
            else:
                # BM25Okapi IDF becomes <= 0 on 1-2 document corpora; fall back to lexical overlap ratio
                doc_tokens = set(tokenize_text(f"{docs[idx].get('title', '')} {docs[idx].get('text', '')}"))
                overlap = len(q_set & doc_tokens)
                if overlap > 0:
                    results.append((docs[idx], round(overlap / max(1, len(q_set)), 4)))
            if len(results) >= top_k:
                break
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
