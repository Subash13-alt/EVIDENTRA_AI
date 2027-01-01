"""Ollama Nomic Embed Text wrapper for local dense embeddings."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from app.config import Settings, get_settings
from services.ollama_service import OllamaService


class OllamaEmbedder:
    """Generates normalized float32 embeddings using Ollama's nomic-embed-text."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.ollama = OllamaService(self.settings)
        self.model_name = self.settings.ollama_embed_model

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self.ollama.embed(texts, model=self.model_name)
        arr = np.asarray(vectors, dtype=np.float32)
        # L2 normalize for cosine similarity via IndexFlatIP
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]
