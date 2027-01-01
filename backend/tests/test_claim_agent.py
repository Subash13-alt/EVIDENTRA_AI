"""Unit tests for Claim Verification RAG Agent."""
from __future__ import annotations

from pathlib import Path

from agents.claim_rag_agent.bm25_search import BM25IndexStore
from agents.claim_rag_agent.claim_agent import ClaimVerificationAgent, detect_script, normalize_claim_text
from app.config import Settings
from app.schemas import ExecutionStatus


def test_claim_normalization_and_script():
    assert normalize_claim_text("  Hello   world  ") == "Hello world"
    assert "Devanagari" in detect_script("यह एक दावा है")
    assert "Tamil" in detect_script("இது ஒரு செய்தி")


def test_claim_agent_reports_dataset_missing_when_kb_empty(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("agents.claim_rag_agent.retriever.HybridRetriever.count_indexed_docs", lambda self: 0)
    agent = ClaimVerificationAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    agent.retriever.kb_dir = tmp_path
    agent.retriever.bm25_store = BM25IndexStore(tmp_path / "bm25")
    agent.retriever.faiss_store.index_dir = tmp_path / "faiss"
    agent.retriever.faiss_store.index_file = tmp_path / "faiss" / "index.faiss"
    agent.retriever.faiss_store.meta_file = tmp_path / "faiss" / "docstore.json"

    res = agent.verify_claim("Fuel subsidy announced today.")
    assert res.execution_status == ExecutionStatus.DATASET_MISSING
    assert res.details["retrieved_evidence"] == []


def test_claim_agent_retrieves_from_local_bm25_without_inventing_citations(tmp_path: Path):
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "press_release.txt").write_text(
        "The Ministry of Energy confirmed on Monday that no new fuel subsidy scheme was announced.",
        encoding="utf-8",
    )

    agent = ClaimVerificationAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db"), OLLAMA_BASE_URL="http://127.0.0.1:59999"))
    agent.retriever.kb_dir = tmp_path
    agent.retriever.bm25_store = BM25IndexStore(tmp_path / "bm25")
    agent.retriever.faiss_store.index_file = tmp_path / "faiss" / "index.faiss"
    agent.retriever.faiss_store.meta_file = tmp_path / "faiss" / "docstore.json"

    res = agent.verify_claim("Ministry of Energy announced new fuel subsidy scheme")
    assert res.execution_status == ExecutionStatus.COMPLETED
    assert len(res.details["retrieved_evidence"]) == 1
    assert res.details["retrieved_evidence"][0]["title"] == "press_release.txt"
