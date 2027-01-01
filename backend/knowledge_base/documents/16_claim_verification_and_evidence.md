# Claim Verification and Evidence Grounding

## Purpose
Claim Verification evaluates explicit user-supplied factual statements—or factual text extracted via OCR / speech-to-text—against retrieved local knowledge base documents using hybrid BM25 + FAISS retrieval and grounded local LLM synthesis.

## Hybrid Retrieval Pipeline
1. Extract claim text from manual input, PDF/DOCX text, OCR (if available), or ASR (if available).
2. If no factual claim is provided or extractable, mark the Claim Verification agent `Not Applicable`—NEVER fabricate a claim or count it as an inconclusive/failed check.
3. Retrieve top-k candidate passages from the local BM25 and FAISS (`nomic-embed-text:latest`) indexes.
4. Pass the actual retrieved passages verbatim into the local synthesis model with instructions to cite only retrieved sources and admit when evidence is insufficient.

## Provenance Discipline
- Dataset-derived records (e.g., labeled news CSV/XLSX samples) carry `dataset_label` strictly as corpus metadata—NOT verified fact-check ground truth.
- Distinguish clearly between:
  - **Built-in forensic reference documents** (authoritative methodology guidance in `backend/knowledge_base/documents/`).
  - **Retrieved corpus records** (unverified contextual dataset items).
  - **Insufficient evidence** (when no retrieved passage actually supports or refutes the claim).
