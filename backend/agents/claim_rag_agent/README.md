# Claim Verification RAG Agent (`agents/claim_rag_agent`)

Specialist agent for grounding text claims against a local fact-check knowledge base.

## Components
- **Normalization & Script Detection:** NFC normalization and Latin/Devanagari/Tamil/code-mixed detection.
- **Embeddings:** `nomic-embed-text:latest` via local Ollama.
- **Dense Search:** `faiss-cpu` (`backend/knowledge_base/faiss_index/`).
- **Lexical Search:** `rank-bm25` (`backend/knowledge_base/bm25_index/`).
- **Reasoning:** `qwen3.5:4b` via local Ollama, constrained strictly to retrieved passages.

## Integrity Rules
- If no local documents or indexes exist, returns `Dataset Missing` cleanly without fabricating citations.
- Retrieved evidence excerpts and LLM interpretation are separated in all responses and reports.
