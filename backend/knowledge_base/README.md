# Local Knowledge Base (`backend/knowledge_base/`)

Used by **Agent 4: Claim Verification RAG Agent** (`bm25_search.py` + `vector_store.py`).

## Subdirectories
- `documents/` — Place verified fact-check articles, press releases, or FEVER/IFCN corpora here (`.txt`, `.md`, `.json`, `.jsonl`, `.csv`).
- `processed/` — Optional normalized/chunked output produced during indexing.
- `embeddings/` — Optional cached embedding arrays.
- `faiss_index/` — Persisted `index.faiss` and `docstore.json`.
- `bm25_index/` — Persisted `bm25.pkl` and `documents.json`.

## Build Command
After adding documents to `documents/`, run:

```powershell
python scripts/build_knowledge_base.py
```
