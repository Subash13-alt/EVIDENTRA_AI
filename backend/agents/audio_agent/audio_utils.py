"""Audio format validation, loading, resampling, and ffmpeg extraction fallback."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Tuple

import numpy as np


SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".mov", ".avi", ".mkv"}


def load_audio_mono(path: Path, target_sr: int = 16000, ffmpeg_path: str = "") -> Tuple[np.ndarray, int, int]:
    """Load audio (or extract audio track from video) as float32 mono waveform at target_sr.

    Returns (waveform_1d_float32, original_sample_rate, original_channels).
    """
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTS:
        raise ValueError(f"Unsupported audio/media extension: {ext}")

    # 1) Try soundfile + librosa first for standard audio containers
    if ext in {".wav", ".flac", ".ogg"}:
        try:
            import soundfile as sf

            data, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
            orig_ch = data.shape[1]
            mono = data.mean(axis=1).astype(np.float32)
            if orig_sr != target_sr:
                mono = _resample_audio(mono, orig_sr, target_sr)
            return mono, int(orig_sr), int(orig_ch)
        except Exception:
            pass

    # 2) Try librosa directly
    if ext in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
        try:
            import librosa

            # Probe original sr without resampling first if lightweight, else load at target_sr
            y, sr = librosa.load(str(path), sr=target_sr, mono=True)
            return y.astype(np.float32), int(sr), 1
        except Exception:
            pass

    # 3) Standard library wave fallback for PCM .wav
    if ext == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                orig_sr = wf.getframerate()
                orig_ch = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
            if orig_ch > 1:
                arr = arr.reshape(-1, orig_ch).mean(axis=1)
            if orig_sr != target_sr:
                arr = _resample_audio(arr, orig_sr, target_sr)
            return arr.astype(np.float32), int(orig_sr), int(orig_ch)
        except Exception:
            pass

    # 4) FFmpeg extraction fallback (supports .mp3, .m4a, .mp4, .mov, etc.)
    ffmpeg_bin = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(f"Could not decode '{path.name}' with soundfile/librosa and ffmpeg was not found on PATH.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "wav",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.strip()[:300]}")
        with wave.open(str(tmp_wav), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return arr, target_sr, 1
    finally:
        tmp_wav.unlink(missing_ok=True)


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    try:
        import librosa

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except Exception:
        # Linear interpolation fallback when librosa is unavailable
        new_len = max(1, int(round(len(audio) * (target_sr / float(orig_sr)))))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def compute_waveform_envelope(audio: np.ndarray, bins: int = 48) -> list[float]:
    """Compute real normalized RMS amplitude envelope bins (0.0 - 1.0) for visualization."""
    if len(audio) == 0 or bins <= 0:
        return []
    chunks = np.array_split(audio, min(bins, len(audio)))
    rms_vals = [float(np.sqrt(np.mean(np.square(c)))) if len(c) else 0.0 for c in chunks]
    peak = max(rms_vals) if rms_vals else 1.0
    if peak <= 1e-8:
        return [0.0 for _ in rms_vals]
    return [round(v / peak, 4) for v in rms_vals]
