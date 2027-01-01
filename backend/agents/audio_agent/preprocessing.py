"""Exact Wav2Vec2-XLS-R ONNX preprocessing matching FTIMSDeepFake/deepfake-audio-detector."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def normalize_wav2vec2_chunk(chunk: np.ndarray) -> np.ndarray:
    """Apply Wav2Vec2FeatureExtractor zero-mean unit-variance normalization."""
    arr = np.asarray(chunk, dtype=np.float32)
    mean = float(np.mean(arr))
    var = float(np.var(arr))
    std = float(np.sqrt(var + 1e-7))
    return ((arr - mean) / std).astype(np.float32)


def chunk_and_preprocess(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    chunk_seconds: float = 10.0,
) -> List[Tuple[float, float, np.ndarray]]:
    """Split waveform into bounded chunks and normalize each to shape (1, samples)."""
    chunk_len = max(sample_rate, int(sample_rate * chunk_seconds))
    total = len(waveform)
    chunks: List[Tuple[float, float, np.ndarray]] = []
    for start in range(0, total, chunk_len):
        end = min(total, start + chunk_len)
        seg = waveform[start:end]
        if len(seg) < int(0.25 * sample_rate):
            continue
        norm = normalize_wav2vec2_chunk(seg)
        chunks.append((round(start / sample_rate, 3), round(end / sample_rate, 3), norm[np.newaxis, :]))
    return chunks
