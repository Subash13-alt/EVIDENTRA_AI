"""Unit tests for Audio Detection Agent."""
from __future__ import annotations

import wave
from pathlib import Path
import numpy as np

from agents.audio_agent.audio_agent import AudioDetectionAgent
from agents.audio_agent.preprocessing import chunk_and_preprocess, normalize_wav2vec2_chunk
from app.config import Settings
from app.schemas import ExecutionStatus, FindingSeverity


def _write_wav(path: Path, seconds: float = 1.5, sr: int = 16000, amplitude: float = 0.2) -> None:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    signal = (amplitude * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())


def test_wav2vec2_normalization_and_chunking():
    arr = np.linspace(-1.0, 1.0, 32000, dtype=np.float32)
    norm = normalize_wav2vec2_chunk(arr)
    assert abs(float(np.mean(norm))) < 1e-4
    assert abs(float(np.std(norm)) - 1.0) < 1e-2
    chunks = chunk_and_preprocess(arr, sample_rate=16000, chunk_seconds=1.0)
    assert len(chunks) == 2


def test_audio_agent_missing_onnx_model(tmp_path: Path):
    wav_path = tmp_path / "tone.wav"
    _write_wav(wav_path, seconds=1.2)
    agent = AudioDetectionAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    agent.detector.onnx_path = tmp_path / "missing.onnx"
    agent.detector.data_path = tmp_path / "missing.onnx.data"

    res = agent.analyze_audio(wav_path, investigation_id="TEST-AUD")
    assert res.execution_status == ExecutionStatus.MODEL_UNAVAILABLE
    assert res.score is None
    assert len(res.details["waveform_envelope"]) > 0


def test_audio_agent_flags_too_short_condition(tmp_path: Path):
    wav_path = tmp_path / "short.wav"
    _write_wav(wav_path, seconds=0.1)
    agent = AudioDetectionAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    res = agent.analyze_audio(wav_path, investigation_id="TEST-SHORT")
    assert res.execution_status == ExecutionStatus.COMPLETED
    assert res.finding_status == FindingSeverity.INCONCLUSIVE
    assert res.details["unsupported_condition"] is True
