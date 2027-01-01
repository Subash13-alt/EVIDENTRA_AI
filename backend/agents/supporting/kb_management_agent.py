"""Agent 12 – Knowledge Base Management Agent.

Keeps document knowledge (backend/knowledge_base/) strictly separate from original datasets
(backend/datasets/claims/). Never modifies, moves, or deletes original datasets.
Ingests verified documents from knowledge_base/documents/ AND optionally extracts a bounded,
deduplicated, provenance-tagged sample of reference news records from datasets/claims/
(clearly preserving dataset_label as metadata, NOT verified fact-check truth).
Supports .txt, .md, .csv, .tsv, .json, .jsonl, .xlsx, .pdf, .docx.
Builds both BM25 and FAISS (Ollama nomic-embed-text) indexes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents.claim_rag_agent.bm25_search import BM25IndexStore
from agents.claim_rag_agent.embeddings import OllamaEmbedder
from agents.claim_rag_agent.retriever import load_kb_documents
from agents.claim_rag_agent.vector_store import FaissVectorStore
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> List[str]:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return [clean] if clean else []
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx_text(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())


def extract_claims_dataset_reference_docs(
    claims_dir: Path,
    max_per_csv: int = 150,
    max_xlsx: int = 150,
) -> List[Dict[str, Any]]:
    """Read-only extraction of a bounded deduplicated sample from preserved datasets/claims/.

    Preserves exact provenance and dataset_label (NEVER presents dataset label as absolute truth).
    """
    docs: List[Dict[str, Any]] = []
    if not claims_dir.exists():
        return docs

    for csv_path in sorted(claims_dir.rglob("*.csv")):
        try:
            # Auto-detect semicolon vs comma delimiter
            sample = csv_path.read_text(encoding="utf-8", errors="replace")[:2048]
            first_line = sample.splitlines()[0] if sample.splitlines() else ""
            delim = ";" if first_line.count(";") > first_line.count(",") else ","
            dataset_name = csv_path.parent.name
            with csv_path.open("r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f, delimiter=delim)
                count = 0
                for idx, row in enumerate(reader):
                    if count >= max_per_csv:
                        break
                    text = str(row.get("text") or row.get("claim") or row.get("title") or "").strip()
                    if len(text) < 40:
                        continue
                    label = str(row.get("label") if row.get("label") is not None else "unknown").strip()
                    # Keep concise excerpt; label strictly marked as dataset metadata
                    docs.append(
                        {
                            "id": f"DS-{dataset_name[:12].replace(' ', '_')}-{csv_path.stem}-{idx}",
                            "title": f"{dataset_name} ({csv_path.name} #{idx})",
                            "source": f"datasets/claims/{csv_path.relative_to(claims_dir).as_posix()}",
                            "label": f"dataset_label={label} (unverified corpus record)",
                            "dataset_origin": dataset_name,
                            "text": text[:1500],
                        }
                    )
                    count += 1
        except Exception as exc:
            logger.warning("Skipping CSV %s: %s", csv_path, exc)

    for xlsx_path in sorted(claims_dir.rglob("*.xlsx")):
        try:
            import openpyxl

            wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
            ws = wb.active
            rows = ws.iter_rows(values_only=True)
            headers = [str(h or f"col_{i}").strip().lower() for i, h in enumerate(next(rows, ()))]
            text_col = next((i for i, h in enumerate(headers) if any(k in h for k in ("text", "news", "claim", "title", "content", "headline"))), 0)
            label_col = next((i for i, h in enumerate(headers) if "label" in h or "class" in h or "target" in h), None)
            count = 0
            for idx, r in enumerate(rows):
                if count >= max_xlsx:
                    break
                if not r or text_col >= len(r) or r[text_col] is None:
                    continue
                txt = str(r[text_col]).strip()
                if len(txt) < 20:
                    continue
                lbl = str(r[label_col]).strip() if label_col is not None and label_col < len(r) and r[label_col] is not None else "unknown"
                docs.append(
                    {
                        "id": f"ML-{xlsx_path.stem}-{idx}",
                        "title": f"Multilingual News ({xlsx_path.name} #{idx})",
                        "source": f"datasets/claims/{xlsx_path.relative_to(claims_dir).as_posix()}",
                        "label": f"dataset_label={lbl} (unverified corpus record)",
                        "dataset_origin": "Multilingual_News_Dataset",
                        "text": txt[:1500],
                    }
                )
                count += 1
            wb.close()
        except Exception as exc:
            logger.warning("Skipping XLSX %s: %s", xlsx_path, exc)

    return docs


def _compute_docs_fingerprint(docs_dir: Path) -> Tuple[str, List[str]]:
    """Compute deterministic SHA-256 fingerprint over native KB document paths and bytes."""
    h = hashlib.sha256()
    file_names: List[str] = []
    if not docs_dir.exists():
        return h.hexdigest(), file_names
    for p in sorted(docs_dir.rglob("*")):
        if not p.is_file() or p.name.lower() == "readme.md":
            continue
        rel = p.relative_to(docs_dir).as_posix()
        file_names.append(rel)
        h.update(rel.encode("utf-8", errors="ignore"))
        try:
            h.update(p.read_bytes())
        except Exception:
            h.update(str(p.stat().st_size).encode("utf-8"))
    return h.hexdigest(), file_names


class KnowledgeBaseManagementAgent:
    """Agent 12: Automated KB document ingestion, deduplication, chunking, BM25 + FAISS builder & RAG diagnostics."""

    agent_id = "kb_management"
    agent_name = "Knowledge Base Management Agent"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def build_indexes(
        self,
        include_claims_dataset_sample: bool = True,
        max_per_csv: int = 80,
        max_xlsx: int = 80,
        skip_faiss: bool = False,
        embed_batch_size: int = 32,
        only_if_changed: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        kb_dir = self.settings.knowledge_base_dir
        docs_dir = kb_dir / "documents"
        processed_dir = kb_dir / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = processed_dir / "kb_manifest.json"
        docs_fingerprint, doc_files = _compute_docs_fingerprint(docs_dir)

        bm25_existing = BM25IndexStore(kb_dir / "bm25_index").is_ready()
        faiss_existing = FaissVectorStore(kb_dir / "faiss_index").is_ready()
        if only_if_changed and manifest_path.is_file() and bm25_existing and (skip_faiss or faiss_existing):
            try:
                prev = json.loads(manifest_path.read_text(encoding="utf-8"))
                if prev.get("docs_fingerprint") == docs_fingerprint:
                    prev["skipped_unchanged"] = True
                    return prev
            except Exception:
                pass

        # 1) Load native KB documents (txt, md, json, jsonl, csv, pdf, docx)
        raw_docs: List[Dict[str, Any]] = load_kb_documents(docs_dir)
        native_count = len(raw_docs)
        for p in sorted(docs_dir.rglob("*")) if docs_dir.exists() else []:
            if not p.is_file():
                continue
            try:
                if p.suffix.lower() == ".pdf":
                    txt = _extract_pdf_text(p)
                    if txt.strip():
                        raw_docs.append(
                            {"id": p.stem, "title": p.name, "source": f"knowledge_base/documents/{p.name}", "text": txt}
                        )
                        native_count += 1
                elif p.suffix.lower() == ".docx":
                    txt = _extract_docx_text(p)
                    if txt.strip():
                        raw_docs.append(
                            {"id": p.stem, "title": p.name, "source": f"knowledge_base/documents/{p.name}", "text": txt}
                        )
                        native_count += 1
            except Exception as exc:
                logger.warning("Failed extracting document %s: %s", p, exc)

        for nd in raw_docs:
            nd.setdefault("label", "forensic_reference")
            nd["_is_native"] = True

        # 2) Optionally pull bounded read-only reference sample from datasets/claims/
        ds_docs: List[Dict[str, Any]] = []
        if include_claims_dataset_sample:
            ds_docs = extract_claims_dataset_reference_docs(
                self.settings.datasets_dir / "claims",
                max_per_csv=max_per_csv,
                max_xlsx=max_xlsx,
            )

        # 3) Deduplicate by content hash & chunk long passages
        seen_hashes = set()
        chunked_docs: List[Dict[str, Any]] = []
        duplicates_removed = 0
        for d in raw_docs + ds_docs:
            text = str(d.get("text") or "").strip()
            if not text:
                continue
            is_native = bool(d.get("_is_native"))
            h = hashlib.sha256(text[:400].lower().encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(h)
            chunks = _chunk_text(text, max_chars=900, overlap=120)
            chunk_cap = 6 if is_native else 3
            for ci, ch in enumerate(chunks[:chunk_cap]):
                doc_id = str(d.get("id") or h[:10]) if len(chunks) == 1 else f"{d.get('id') or h[:10]}_c{ci}"
                chunked_docs.append(
                    {
                        "id": doc_id,
                        "title": str(d.get("title") or "Untitled"),
                        "source": str(d.get("source") or "local"),
                        "label": str(d.get("label") or "context"),
                        "url": d.get("url"),
                        "text": ch,
                    }
                )

        if not chunked_docs:
            return {
                "status": "EMPTY",
                "indexed_documents": 0,
                "native_kb_documents": native_count,
                "native_doc_files": doc_files,
                "docs_fingerprint": docs_fingerprint,
                "dataset_sample_documents": len(ds_docs),
                "duplicates_removed": duplicates_removed,
                "bm25_ready": False,
                "faiss_ready": False,
                "warnings": ["No documents found in knowledge_base/documents/ or datasets/claims/."],
            }

        # Save processed normalized manifest
        proc_file = processed_dir / "indexed_corpus.jsonl"
        with proc_file.open("w", encoding="utf-8") as f:
            for item in chunked_docs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        # 4) Build BM25 index
        bm25 = BM25IndexStore(kb_dir / "bm25_index")
        bm25.build_and_save(chunked_docs)
        bm25_ready = bm25.is_ready()

        # 5) Build FAISS dense index via Ollama nomic-embed-text (batched)
        faiss_ready = False
        faiss_error = None
        if not skip_faiss:
            try:
                import numpy as np

                embedder = OllamaEmbedder(self.settings)
                texts = [f"{d['title']}\n{d['text']}" for d in chunked_docs]
                vectors_list: List[np.ndarray] = []
                for i in range(0, len(texts), embed_batch_size):
                    batch = texts[i : i + embed_batch_size]
                    arr = np.asarray(embedder.embed_texts(batch), dtype=np.float32)
                    if arr.ndim == 2:
                        vectors_list.append(arr)
                vec_mat = np.vstack(vectors_list) if vectors_list else np.zeros((0, 0), dtype=np.float32)
                if vec_mat.size > 0:
                    norms = np.linalg.norm(vec_mat, axis=1, keepdims=True)
                    vec_mat = vec_mat / np.maximum(norms, 1e-8)
                faiss_store = FaissVectorStore(kb_dir / "faiss_index")
                faiss_store.build_and_save(vec_mat, chunked_docs)
                faiss_ready = faiss_store.is_ready()
            except Exception as exc:
                faiss_error = str(exc)
                logger.warning("FAISS build failed (%s); BM25 remains active.", exc)

        summary = {
            "agent_id": self.agent_id,
            "status": "READY" if bm25_ready else "ERROR",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "processing_time_sec": round(time.perf_counter() - t0, 2),
            "docs_fingerprint": docs_fingerprint,
            "native_doc_files": doc_files,
            "native_kb_documents": native_count,
            "native_chunks_indexed": sum(1 for c in chunked_docs if c.get("label") == "forensic_reference"),
            "dataset_sample_documents": len(ds_docs),
            "duplicates_removed": duplicates_removed,
            "indexed_documents": len(chunked_docs),
            "bm25_ready": bm25_ready,
            "faiss_ready": faiss_ready,
            "faiss_error": faiss_error,
            "skipped_unchanged": False,
            "note": (
                "Original datasets in backend/datasets/claims/ were read read-only and never modified. "
                "Dataset labels are preserved strictly as metadata and NOT treated as verified fact-check proof."
            ),
        }
        manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def get_rag_status(self) -> Dict[str, Any]:
        """Return live diagnostic status of local RAG documents, indexes, and Ollama models."""
        from services.ollama_service import OllamaService

        kb_dir = self.settings.knowledge_base_dir
        docs_dir = kb_dir / "documents"
        manifest_path = kb_dir / "processed" / "kb_manifest.json"
        docs_fp, doc_files = _compute_docs_fingerprint(docs_dir)
        manifest: Dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        bm25_store = BM25IndexStore(kb_dir / "bm25_index")
        faiss_store = FaissVectorStore(kb_dir / "faiss_index")
        bm25_ready = bm25_store.is_ready()
        faiss_ready = faiss_store.is_ready()
        indexed_chunks = 0
        native_chunks = 0
        if bm25_store.meta_file.is_file():
            try:
                meta = json.loads(bm25_store.meta_file.read_text(encoding="utf-8"))
                indexed_chunks = len(meta)
                native_chunks = sum(1 for c in meta if c.get("label") == "forensic_reference")
            except Exception:
                pass

        ollama_health = OllamaService(self.settings).check_health()
        needs_reindex = (not bm25_ready) or (manifest.get("docs_fingerprint") != docs_fp)

        return {
            "status": "READY" if (bm25_ready and faiss_ready and ollama_health.get("running")) else ("PARTIAL" if bm25_ready else "EMPTY"),
            "native_doc_count": len(doc_files),
            "native_doc_files": doc_files,
            "indexed_chunks": indexed_chunks,
            "native_chunks_indexed": native_chunks,
            "dataset_sample_documents": manifest.get("dataset_sample_documents", 0),
            "bm25_ready": bm25_ready,
            "faiss_ready": faiss_ready,
            "docs_fingerprint": docs_fp,
            "manifest_fingerprint": manifest.get("docs_fingerprint"),
            "needs_reindex": needs_reindex,
            "last_indexed_at": manifest.get("generated_at"),
            "faiss_error": manifest.get("faiss_error"),
            "ollama": ollama_health,
        }

    def query_rag(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Run end-to-end diagnostic RAG query: hybrid retrieval -> context injection -> local Ollama grounded answer."""
        from agents.claim_rag_agent.retriever import HybridRetriever
        from services.ollama_service import OllamaService

        clean_q = (question or "").strip()
        if not clean_q:
            return {"status": "ERROR", "question": "", "errors": ["Question cannot be empty."]}

        retriever = HybridRetriever(self.settings)
        kb_available, ranked_items, retrieval_warnings = retriever.retrieve(clean_q, top_k=max(1, min(top_k, 10)))

        retrieved_chunks: List[Dict[str, Any]] = []
        source_names: List[str] = []
        retrieval_modes: List[str] = []
        for item in ranked_items:
            d = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            retrieved_chunks.append(d)
            src = d.get("source") or d.get("title") or "unknown"
            if src not in source_names:
                source_names.append(src)
            rm = d.get("retrieval_method") or d.get("method")
            if rm and rm not in retrieval_modes:
                retrieval_modes.append(rm)

        if not kb_available or not retrieved_chunks:
            return {
                "status": "INSUFFICIENT_EVIDENCE",
                "question": clean_q,
                "kb_available": kb_available,
                "retrieved_chunks": [],
                "source_names": [],
                "context_passed_to_llm": False,
                "context_char_count": 0,
                "llm_model_used": None,
                "answer": "Insufficient evidence: no relevant passages were found in the local knowledge base.",
                "grounded_sources": [],
                "insufficient_evidence": True,
                "retrieval_modes_used": retrieval_modes,
                "errors": retrieval_warnings,
            }

        context_lines = []
        for idx, ch in enumerate(retrieved_chunks, 1):
            label_tag = ch.get("label") or "context"
            src = ch.get("source") or ch.get("title") or f"doc_{idx}"
            excerpt = str(ch.get("excerpt") or ch.get("text") or "").strip()
            context_lines.append(f"[{idx}] ({src} | {label_tag}): {excerpt}")
        context_block = "\n\n".join(context_lines)

        system_prompt = (
            "You are the EVIDENTRA AI forensic reference assistant. Answer strictly using the provided "
            "retrieved context passages. Cite source filenames in brackets like [01_image_forensics.md]. "
            "If the context does not contain enough information, state clearly that local evidence is insufficient. "
            "Do not invent facts, metrics, or citations."
        )
        user_prompt = (
            f"Question: {clean_q}\n\n"
            f"Retrieved Context Passages:\n{context_block}\n\n"
            "Provide a concise, grounded answer (3-6 sentences) citing the exact source filenames used."
        )

        ollama = OllamaService(self.settings)
        answer_text, model_used, llm_errors = ollama.generate_with_fallback(
            prompt=user_prompt,
            primary_model=self.settings.ollama_lead_model,
            fallback_model=self.settings.ollama_secondary_model,
            system=system_prompt,
            temperature=0.1,
            num_predict=320,
        )

        if not answer_text:
            return {
                "status": "RETRIEVAL_ONLY",
                "question": clean_q,
                "kb_available": True,
                "retrieved_chunks": retrieved_chunks,
                "source_names": source_names,
                "context_passed_to_llm": False,
                "context_char_count": len(context_block),
                "llm_model_used": None,
                "answer": "Retrieval succeeded, but local Ollama generation was unavailable. Review the retrieved passages below.",
                "grounded_sources": source_names,
                "insufficient_evidence": False,
                "retrieval_modes_used": retrieval_modes,
                "errors": retrieval_warnings + llm_errors,
            }

        grounded = [s for s in source_names if Path(s).name in answer_text or s in answer_text] or source_names
        low_ans = answer_text.lower()
        insuff = any(
            phrase in low_ans
            for phrase in ("evidence is insufficient", "insufficient evidence", "not enough information")
        )

        return {
            "status": "OK",
            "question": clean_q,
            "kb_available": True,
            "retrieved_chunks": retrieved_chunks,
            "source_names": source_names,
            "context_passed_to_llm": True,
            "context_char_count": len(context_block),
            "llm_model_used": model_used,
            "answer": answer_text,
            "grounded_sources": grounded,
            "insufficient_evidence": insuff,
            "retrieval_modes_used": retrieval_modes,
            "errors": retrieval_warnings + llm_errors,
        }
