"""Local AI-generated document text detector module using Hello-SimpleAI/chatgpt-detector-roberta.

Integrated strictly as a SEPARATE module inside the existing Document Forensics Agent:
- Lazy-loaded via central ModelManager (never loaded at FastAPI startup).
- Reuses loaded model within the same process when safe; supports sequential unloading for 6 GB VRAM / 16 GB RAM.
- Uses CPU fallback if CUDA is unavailable or runs out of memory.
- Splits long documents into overlapping token windows within RoBERTa's 512-token limit.
- Reports exact analyzed text coverage and NEVER treats raw softmax scores as calibrated probabilities.
- Never generates fake predictions when model files are missing or text is insufficient.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agents.document_agent.schemas import AIGeneratedContentAssessment
from app.config import Settings, get_settings
from services.model_manager import get_model_manager

logger = logging.getLogger(__name__)

MODEL_ID = "Hello-SimpleAI/chatgpt-detector-roberta"
MAX_POSITION_TOKENS = 512
CHUNK_CONTENT_TOKENS = 450  # leaves room for <s> and </s>
CHUNK_OVERLAP_TOKENS = 50
MAX_CHUNKS_ANALYZED = 24
MIN_WORDS_FOR_DETECTION = 30
MIN_CHARS_FOR_DETECTION = 150

DEFAULT_LIMITATIONS = [
    "Model Hello-SimpleAI/chatgpt-detector-roberta was trained primarily on English ChatGPT vs. Human (HC3) text.",
    "Newer AI models, paraphrased or human-edited AI text, non-English documents, and short formal boilerplate may cause false positives or false negatives.",
    "Raw model softmax scores are NOT calibrated probabilities of AI authorship.",
    "AI-generated content does NOT automatically mean a document is forged or tampered with; file authenticity is assessed separately.",
]


class DocumentAITextDetector:
    """Lazy-loaded local RoBERTa AI-generated text detector for Document Forensics Agent."""

    registry_key = "document_ai_text"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_dir = self.settings.models_dir / "document_ai_text"
        self.weights_path = self.model_dir / "pytorch_model.bin"
        self.config_path = self.model_dir / "config.json"

    def is_available(self) -> bool:
        return (
            self.weights_path.is_file()
            and self.weights_path.stat().st_size > 10_000_000
            and self.config_path.is_file()
        )

    def _load_model(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        mgr = get_model_manager(self.settings)
        device = mgr.resolve_torch_device()
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)

        # Safe GPU placement with automatic CPU fallback on CUDA OOM
        try:
            model.to(device)
        except Exception as exc:
            if device != "cpu":
                logger.warning("Falling back to CPU for %s due to GPU memory/load error: %s", MODEL_ID, exc)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                device = "cpu"
                model.to("cpu")
            else:
                raise
        model.eval()
        return (model, tokenizer), device

    @staticmethod
    def _build_token_windows(token_ids: List[int]) -> Tuple[List[Tuple[int, int, List[int]]], List[int]]:
        """Slice raw token IDs into overlapping chunks within RoBERTa's token limit.

        Returns (all_windows[(start, end, ids)], selected_indices).
        """
        total = len(token_ids)
        if total == 0:
            return [], []
        windows: List[Tuple[int, int, List[int]]] = []
        step = max(1, CHUNK_CONTENT_TOKENS - CHUNK_OVERLAP_TOKENS)
        start = 0
        while start < total:
            end = min(total, start + CHUNK_CONTENT_TOKENS)
            windows.append((start, end, token_ids[start:end]))
            if end == total:
                break
            start += step

        if len(windows) <= MAX_CHUNKS_ANALYZED:
            selected = list(range(len(windows)))
        else:
            # Evenly cover beginning, middle, and end of long documents
            selected = sorted({int(i) for i in np.linspace(0, len(windows) - 1, MAX_CHUNKS_ANALYZED)})
        return windows, selected

    def analyze_text(self, text: str, unload_after: bool = True) -> AIGeneratedContentAssessment:
        """Analyze extracted document text and return a separate AIGeneratedContentAssessment."""
        cleaned = " ".join((text or "").split()).strip()
        word_count = len(cleaned.split()) if cleaned else 0
        char_count = len(cleaned)

        if not self.is_available():
            return AIGeneratedContentAssessment(
                status="UNAVAILABLE",
                assessment="Detector unavailable",
                model_name=MODEL_ID,
                model_available=False,
                supporting_findings=[
                    f"Local model weights not found at {self.model_dir}.",
                    "Run `scripts/download_models.py --doc-ai` to enable local AI-generated document text detection.",
                ],
                limitations=DEFAULT_LIMITATIONS,
                explanation=(
                    "The AI-generated content assessment could not be performed because the local model "
                    f"({MODEL_ID}) was unavailable. Document analysis continued using the available forensic checks."
                ),
            )

        if char_count < MIN_CHARS_FOR_DETECTION or word_count < MIN_WORDS_FOR_DETECTION:
            return AIGeneratedContentAssessment(
                status="INSUFFICIENT_TEXT",
                assessment="Inconclusive",
                model_name=MODEL_ID,
                model_available=True,
                supporting_findings=[
                    f"Extracted readable text is insufficient for reliable detection ({word_count} word(s), {char_count} character(s); minimum recommended is {MIN_WORDS_FOR_DETECTION} words / {MIN_CHARS_FOR_DETECTION} characters)."
                ],
                limitations=DEFAULT_LIMITATIONS,
                explanation=(
                    "The AI-generated content assessment is inconclusive because the extracted document text "
                    f"({word_count} word(s), {char_count} character(s)) was insufficient for reliable analysis "
                    f"(minimum {MIN_WORDS_FOR_DETECTION} words required). No AI or human authorship prediction was forced."
                ),
            )

        mgr = get_model_manager(self.settings)
        try:
            (model, tokenizer), device = mgr.get_or_load(
                self.registry_key,
                self._load_model,
                heavy=True,
            )
        except Exception as exc:
            logger.exception("Failed loading %s", MODEL_ID)
            return AIGeneratedContentAssessment(
                status="ERROR",
                assessment="Detector unavailable",
                model_name=MODEL_ID,
                model_available=False,
                error=str(exc),
                supporting_findings=[f"Model loading failed: {exc}"],
                limitations=DEFAULT_LIMITATIONS,
                explanation=(
                    "The AI-generated content assessment could not be performed because the local model "
                    f"({MODEL_ID}) failed to load ({exc}). Document analysis continued using the available forensic checks."
                ),
            )

        try:
            import torch

            # Tokenize entire document without truncation so we know exact total token count & coverage
            encoded = tokenizer(
                cleaned,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )
            token_ids: List[int] = list(encoded.get("input_ids") or [])
            total_tokens = len(token_ids)
            if total_tokens < 15:
                return AIGeneratedContentAssessment(
                    status="INSUFFICIENT_TEXT",
                    assessment="Inconclusive",
                    model_name=MODEL_ID,
                    model_available=True,
                    execution_device=device,
                    total_tokens=total_tokens,
                    supporting_findings=[f"Tokenized document contains only {total_tokens} token(s), insufficient for reliable inference."],
                    limitations=DEFAULT_LIMITATIONS,
                    explanation=(
                        "The AI-generated content assessment is inconclusive because the tokenized document text "
                        f"contained only {total_tokens} token(s). Additional readable content is required."
                    ),
                )

            windows, selected = self._build_token_windows(token_ids)
            bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0
            eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2

            # Verified id2label from HuggingFace config.json: {"0": "Human", "1": "ChatGPT"}
            id2label = getattr(model.config, "id2label", {0: "Human", 1: "ChatGPT"})
            ai_idx = 1
            human_idx = 0
            for k, v in id2label.items():
                lbl = str(v).lower()
                if "chatgpt" in lbl or "ai" in lbl or "machine" in lbl or "fake" in lbl:
                    ai_idx = int(k)
                elif "human" in lbl or "real" in lbl:
                    human_idx = int(k)

            covered_mask = np.zeros(total_tokens, dtype=bool)
            chunk_preds: List[Dict[str, Any]] = []
            ai_scores: List[float] = []
            human_scores: List[float] = []
            weights: List[float] = []

            for w_idx in selected:
                st, en, sub_ids = windows[w_idx]
                covered_mask[st:en] = True
                seq = [bos_id] + sub_ids[: MAX_POSITION_TOKENS - 2] + [eos_id]
                input_ids = torch.tensor([seq], dtype=torch.long, device=device)
                attn_mask = torch.ones_like(input_ids, device=device)

                try:
                    with torch.no_grad():
                        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
                except RuntimeError as rt_exc:
                    if device != "cpu" and "out of memory" in str(rt_exc).lower():
                        logger.warning("CUDA OOM during %s inference; retrying chunk on CPU.", MODEL_ID)
                        torch.cuda.empty_cache()
                        device = "cpu"
                        model.to("cpu")
                        input_ids = input_ids.to("cpu")
                        attn_mask = attn_mask.to("cpu")
                        with torch.no_grad():
                            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
                    else:
                        raise

                p_ai = float(probs[ai_idx])
                p_human = float(probs[human_idx])
                raw_lbl = str(id2label.get(ai_idx if p_ai >= p_human else human_idx, "ChatGPT" if p_ai >= p_human else "Human"))

                ai_scores.append(p_ai)
                human_scores.append(p_human)
                weights.append(float(len(sub_ids)))
                chunk_preds.append(
                    {
                        "chunk_index": w_idx + 1,
                        "token_start": st,
                        "token_end": en,
                        "token_count": en - st,
                        "raw_label": raw_lbl,
                        "raw_ai_score": round(p_ai, 4),
                        "raw_human_score": round(p_human, 4),
                    }
                )

            analyzed_tokens = int(np.sum(covered_mask))
            cov_ratio = round(analyzed_tokens / float(total_tokens), 4)
            cov_pct = round(cov_ratio * 100.0, 1)

            # Length-weighted aggregation so a tiny trailing chunk cannot outweigh full passages
            w_arr = np.asarray(weights, dtype=np.float64)
            mean_ai = float(np.average(ai_scores, weights=w_arr))
            mean_human = float(np.average(human_scores, weights=w_arr))
            n_chunks = len(chunk_preds)
            ai_chunks = sum(1 for s in ai_scores if s >= 0.50)
            human_chunks = n_chunks - ai_chunks
            ai_frac = ai_chunks / float(n_chunks)
            human_frac = human_chunks / float(n_chunks)

            # Conservative classification — never treat a single noisy chunk as proof
            if n_chunks == 1:
                if mean_ai >= 0.80:
                    assessment_label = "Likely AI-generated"
                elif mean_ai <= 0.20:
                    assessment_label = "Likely Human-written"
                else:
                    assessment_label = "Inconclusive"
            else:
                if mean_ai >= 0.70 and ai_frac >= 0.60:
                    assessment_label = "Likely AI-generated"
                elif mean_ai <= 0.30 and human_frac >= 0.60:
                    assessment_label = "Likely Human-written"
                else:
                    assessment_label = "Inconclusive"

            pred_class_raw = "ChatGPT" if mean_ai >= mean_human else "Human"

            supporting = [
                f"Model {MODEL_ID} analyzed {n_chunks}/{len(windows)} chunk(s) covering {analyzed_tokens}/{total_tokens} tokens ({cov_pct}%).",
                f"Length-weighted raw model scores (uncalibrated): AI={mean_ai:.4f}, Human={mean_human:.4f}.",
                f"Chunk distribution: {ai_chunks} chunk(s) favored AI-generated class, {human_chunks} chunk(s) favored Human-written class.",
            ]
            if cov_ratio < 0.99:
                supporting.append(
                    f"Long document sampled across {n_chunks} evenly spaced windows ({cov_pct}% token coverage) to keep local inference responsive."
                )

            if assessment_label == "Likely AI-generated":
                explanation = (
                    f"The AI-generated content detector ({MODEL_ID}) identified characteristics associated with AI-generated writing "
                    f"in the extracted document text ({ai_chunks} of {n_chunks} analyzed chunk(s) leaned toward AI; uncalibrated mean raw AI score {mean_ai:.2f}, "
                    f"covering {cov_pct}% of extracted tokens). This suggests that the content may have been generated using an AI system. "
                    "However, this prediction is not definitive proof of AI authorship and is separate from file tampering or authenticity checks."
                )
            elif assessment_label == "Likely Human-written":
                explanation = (
                    f"The AI-generated content detector ({MODEL_ID}) classified the analyzed text as more consistent with human-written content "
                    f"({human_chunks} of {n_chunks} analyzed chunk(s) leaned toward Human; uncalibrated mean raw AI score {mean_ai:.2f}, "
                    f"covering {cov_pct}% of extracted tokens). This does not guarantee that AI assistance was not used, "
                    "and it is separate from document tampering and authenticity verification."
                )
            else:
                explanation = (
                    f"The AI-generated content assessment is inconclusive because the detector ({MODEL_ID}) produced mixed or borderline scores "
                    f"across the analyzed text (uncalibrated mean raw AI score {mean_ai:.2f}; {ai_chunks} AI-leaning vs {human_chunks} Human-leaning chunk(s), "
                    f"covering {cov_pct}% of extracted tokens). The model could not reliably distinguish AI-generated from human-written authorship."
                )

            return AIGeneratedContentAssessment(
                status="COMPLETED",
                assessment=assessment_label,
                model_name=MODEL_ID,
                model_available=True,
                execution_device=device,
                predicted_label=pred_class_raw,
                raw_ai_score=round(mean_ai, 4),
                raw_human_score=round(mean_human, 4),
                score_calibrated=False,
                chunks_analyzed=n_chunks,
                total_chunks=len(windows),
                analyzed_tokens=analyzed_tokens,
                total_tokens=total_tokens,
                text_coverage_ratio=cov_ratio,
                text_coverage_percent=cov_pct,
                chunk_predictions=chunk_preds,
                supporting_findings=supporting,
                limitations=DEFAULT_LIMITATIONS,
                explanation=explanation,
            )
        except Exception as exc:
            logger.exception("AI text detection inference failed")
            return AIGeneratedContentAssessment(
                status="ERROR",
                assessment="Inconclusive",
                model_name=MODEL_ID,
                model_available=True,
                error=str(exc),
                supporting_findings=[f"Inference failed: {exc}"],
                limitations=DEFAULT_LIMITATIONS,
                explanation=(
                    f"The AI-generated content assessment is inconclusive because an inference error occurred "
                    f"while running {MODEL_ID} ({exc}). Document analysis continued using the available forensic checks."
                ),
            )
        finally:
            if unload_after:
                mgr.unload(self.registry_key)
