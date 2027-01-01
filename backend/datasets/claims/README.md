# Claim Evaluation Datasets (`backend/datasets/claims/`)

Place external claim-verification evaluation datasets here (such as **FEVER** `shared_task_dev.jsonl` / `train.jsonl` or IFCN fact-check evaluation splits).

## Important Distinction
- `backend/datasets/claims/` holds **evaluation/benchmark** claim sets (configured via `dataset_config.json`).
- `backend/knowledge_base/documents/` holds the **retrieval corpus** indexed by FAISS and BM25 for live RAG inference.
