"""Build BM25 and FAISS CPU knowledge-base indexes via Agent 12 (KB Management Agent)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from agents.supporting.kb_management_agent import KnowledgeBaseManagementAgent
from app.config import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest documents and build BM25 + FAISS KB indexes.")
    parser.add_argument("--no-dataset-sample", action="store_true", help="Only index backend/knowledge_base/documents/")
    parser.add_argument("--max-per-csv", type=int, default=80, help="Max reference records sampled per claims CSV")
    parser.add_argument("--max-xlsx", type=int, default=80, help="Max reference records sampled per claims XLSX")
    parser.add_argument("--skip-faiss", action="store_true", help="Build BM25 index only (skip Ollama embeddings)")
    args = parser.parse_args()

    agent = KnowledgeBaseManagementAgent(get_settings())
    result = agent.build_indexes(
        include_claims_dataset_sample=not args.no_dataset_sample,
        max_per_csv=args.max_per_csv,
        max_xlsx=args.max_xlsx,
        skip_faiss=args.skip_faiss,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("bm25_ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
