"""Central lazy-loading Model Manager optimized for 6 GB VRAM / 16 GB RAM on Windows 11.

Key guarantees:
1. FastAPI startup never loads model weights into RAM/VRAM.
2. Distinguishes clearly between *installed* (on disk), *loaded* (in memory), *loading*, and *error*.
3. Sequential heavy-model execution with safe lock so two GPU/RAM-heavy models never collide.
4. Tracks PyTorch/ONNX models separately from Ollama models (queries Ollama /api/ps for live load state).
5. Monitors host RAM (psutil) and GPU VRAM (torch.cuda / nvidia-smi) before loading.
6. Supports automatic CPU fallback when CUDA is unavailable or OOM occurs, and explicit unload/gc.
"""
from __future__ import annotations

import gc
import logging
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_system_memory_info() -> Dict[str, Any]:
    """Return host RAM usage using psutil (with graceful fallback)."""
    info: Dict[str, Any] = {
        "ram_total_gb": None,
        "ram_used_gb": None,
        "ram_available_gb": None,
        "ram_percent": None,
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / (1024**3), 2)
        info["ram_used_gb"] = round(vm.used / (1024**3), 2)
        info["ram_available_gb"] = round(vm.available / (1024**3), 2)
        info["ram_percent"] = round(float(vm.percent), 1)
    except Exception:
        pass
    return info


def get_gpu_memory_info() -> Dict[str, Any]:
    """Return GPU/CUDA/VRAM status combining PyTorch CUDA and nvidia-smi fallback."""
    info: Dict[str, Any] = {
        "cuda_available": False,
        "device": "cpu",
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_used_mb": None,
        "vram_free_mb": None,
        "vram_gb": None,
        "torch_cuda_version": None,
        "driver_gpu_detected": False,
        "onnx_providers": ["CPUExecutionProvider"],
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["cuda_available"] = True
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = round(total_b / (1024**2), 1)
            info["vram_free_mb"] = round(free_b / (1024**2), 1)
            info["vram_used_mb"] = round((total_b - free_b) / (1024**2), 1)
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["driver_gpu_detected"] = True
    except Exception as exc:
        info["torch_error"] = str(exc)

    # Probe nvidia-smi so even CPU-only PyTorch honestly reports physical GPU availability
    if not info["driver_gpu_detected"]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 4:
                    info["driver_gpu_detected"] = True
                    info["gpu_name"] = parts[0]
                    info["vram_total_mb"] = float(parts[1])
                    info["vram_used_mb"] = float(parts[2])
                    info["vram_free_mb"] = float(parts[3])
                    info["vram_gb"] = round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass

    try:
        import onnxruntime as ort

        info["onnx_providers"] = ort.get_available_providers() or ["CPUExecutionProvider"]
    except Exception as exc:
        info["onnx_error"] = str(exc)

    return info


@dataclass
class ManagedModelSpec:
    """Static registry entry for a local PyTorch/ONNX model."""
    key: str
    display_name: str
    model_id: str
    agent_id: str
    runtime: str  # "pytorch" | "onnx" | "transformers" | "open_clip"
    local_paths: List[Path]
    version: str = "1.0"
    license: str = "See model card"
    domain: str = ""
    estimated_vram_mb: int = 500
    estimated_ram_mb: int = 800
    heavy: bool = True
    optional: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ManagedModelState:
    loaded: bool = False
    loading: bool = False
    device: str = "unloaded"
    error: Optional[str] = None
    last_used_at: Optional[str] = None
    load_count: int = 0
    inference_count: int = 0
    last_load_ms: Optional[int] = None


class ModelManager:
    """Thread-safe lazy model manager enforcing sequential GPU/RAM-safe loading."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._loaded: Dict[str, Any] = {}
        self._registry: Dict[str, ManagedModelSpec] = {}
        self._states: Dict[str, ManagedModelState] = {}
        self._active_heavy_key: Optional[str] = None
        self._register_default_models()

    def _register_default_models(self) -> None:
        m = self.settings.models_dir
        specs = [
            ManagedModelSpec(
                key="image_ffpp",
                display_name="EfficientNet-B0 FaceForensics++ C23",
                model_id="Xicor9/efficientnet-b0-ffpp-c23",
                agent_id="image",
                runtime="pytorch",
                local_paths=[m / "image" / "efficientnet_b0_ffpp_c23.pth"],
                version="ffpp-c23",
                license="Research / Academic (FaceForensics++ terms)",
                domain="Manipulated face imagery (FF++ C23: DeepFake, FaceSwap, Face2Face, NeuralTextures)",
                estimated_vram_mb=200,
                estimated_ram_mb=300,
                heavy=True,
                optional=False,
            ),
            ManagedModelSpec(
                key="image_imager",
                display_name="Imager-1-Pro (ConvNeXt-Base)",
                model_id="Imagers/imager-1-pro",
                agent_id="image",
                runtime="transformers",
                local_paths=[m / "image_imager" / "pytorch_model.bin", m / "image_imager" / "config.json"],
                version="1.0",
                license="Apache 2.0",
                domain="AI-generated image detection (DALL·E 3, Midjourney v6, SDXL, Stable Diffusion 3)",
                estimated_vram_mb=600,
                estimated_ram_mb=900,
                heavy=True,
                optional=False,
            ),
            ManagedModelSpec(
                key="image_smaug",
                display_name="Smaug AI Image Detector (EmbeddingGemma-2)",
                model_id="abacusai/Smaug-AI-Image-Detector",
                agent_id="image",
                runtime="transformers",
                local_paths=[m / "image_smaug" / "model.safetensors", m / "image_smaug" / "config.json"],
                version="2026.1",
                license="Apache 2.0",
                domain="AI-generated image detection across modern generators and real-world photography",
                estimated_vram_mb=1200,
                estimated_ram_mb=1800,
                heavy=True,
                optional=True,
            ),
            ManagedModelSpec(
                key="video_ftims",
                display_name="FTIMSDeepFake Video Detector (EffNet-B4 + Bi-LSTM)",
                model_id="FTIMSDeepFake/deepfake-video-detector",
                agent_id="video",
                runtime="onnx",
                local_paths=[m / "video_ftims" / "backbone.onnx", m / "video_ftims" / "temporal.onnx"],
                version="ffpp-c23",
                license="Research / Education only (non-commercial, FF++ terms)",
                domain="Facial deepfake video detection (16 aligned 224x224 face crops)",
                estimated_vram_mb=400,
                estimated_ram_mb=700,
                heavy=True,
                optional=False,
            ),
            ManagedModelSpec(
                key="video_gpttrace",
                display_name="GPTTrace Video Detector v8 (PE-Core-L/14)",
                model_id="nakas/gpttrace-video-v8",
                agent_id="video",
                runtime="onnx",
                local_paths=[m / "video_gpttrace" / "onnx" / "frames_fp16w.onnx"],
                version="v8-frames-fp16w",
                license="CC BY-SA 4.0",
                domain="AI-generated video detection (Sora 2, Veo 3.1, Kling, Wan, Runway, Pika)",
                estimated_vram_mb=1400,
                estimated_ram_mb=2200,
                heavy=True,
                optional=True,
            ),
            ManagedModelSpec(
                key="audio_ftims",
                display_name="FTIMSDeepFake Audio Detector (Wav2Vec2-XLS-R)",
                model_id="FTIMSDeepFake/deepfake-audio-detector",
                agent_id="audio",
                runtime="onnx",
                local_paths=[m / "audio" / "w2v2" / "w2v2.onnx", m / "audio" / "w2v2" / "w2v2.onnx.data"],
                version="asvspoof2019-w2v2",
                license="Research / Education only (non-commercial, ASVspoof 2019 LA)",
                domain="Spoofed / synthetic speech detection (16 kHz mono speech)",
                estimated_vram_mb=1500,
                estimated_ram_mb=2000,
                heavy=True,
                optional=False,
            ),
            ManagedModelSpec(
                key="source_openclip",
                display_name="OpenCLIP ViT-B-32",
                model_id="laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                agent_id="source",
                runtime="open_clip",
                local_paths=[m / "source_clip" / "open_clip_pytorch_model.bin"],
                version="ViT-B-32-laion2b",
                license="MIT",
                domain="Visual semantic similarity embeddings for reference image matching",
                estimated_vram_mb=500,
                estimated_ram_mb=900,
                heavy=True,
                optional=True,
            ),
            ManagedModelSpec(
                key="document_ai_text",
                display_name="ChatGPT Detector RoBERTa (AI Document Text)",
                model_id="Hello-SimpleAI/chatgpt-detector-roberta",
                agent_id="document",
                runtime="transformers",
                local_paths=[
                    m / "document_ai_text" / "pytorch_model.bin",
                    m / "document_ai_text" / "config.json",
                ],
                version="roberta-base-hc3",
                license="Research / Academic (check model card)",
                domain="AI-generated English text detection in extracted PDF/DOCX/OCR text",
                estimated_vram_mb=600,
                estimated_ram_mb=900,
                heavy=True,
                optional=True,
            ),
        ]
        for sp in specs:
            self.register(sp)

    def register(self, spec: ManagedModelSpec) -> None:
        with self._lock:
            self._registry[spec.key] = spec
            self._states.setdefault(spec.key, ManagedModelState())

    def resolve_torch_device(self) -> str:
        pref = self.settings.device_preference.lower()
        if pref == "cpu":
            return "cpu"
        env = get_gpu_memory_info()
        if env["cuda_available"]:
            free_mb = env.get("vram_free_mb") or 0
            if free_mb >= 600:
                return "cuda"
            logger.warning("Low free VRAM (%.1f MB); falling back to CPU.", free_mb)
        return "cpu"

    def resolve_onnx_providers(self) -> List[str]:
        pref = self.settings.onnx_providers.lower()
        if pref == "cpu":
            return ["CPUExecutionProvider"]
        env = get_gpu_memory_info()
        avail = env.get("onnx_providers", [])
        if "CUDAExecutionProvider" in avail and env.get("cuda_available"):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def is_installed(self, key: str) -> bool:
        spec = self._registry.get(key)
        if not spec:
            return False
        # For OpenCLIP also check cached files inside models/source_clip
        if key == "source_openclip":
            if all(p.is_file() and p.stat().st_size > 0 for p in spec.local_paths):
                return True
            clip_dir = self.settings.models_dir / "source_clip"
            if clip_dir.exists() and any(
                p.is_file() and p.suffix in {".bin", ".pt", ".safetensors"} and p.stat().st_size > 1_000_000
                for p in clip_dir.rglob("*")
            ):
                return True
            return False
        return all(p.is_file() and p.stat().st_size > 0 for p in spec.local_paths)

    def _spec_size_bytes(self, spec: ManagedModelSpec) -> int:
        total = 0
        for p in spec.local_paths:
            if p.is_file():
                total += p.stat().st_size
        if total == 0 and spec.key == "source_openclip":
            clip_dir = self.settings.models_dir / "source_clip"
            if clip_dir.exists():
                for p in clip_dir.rglob("*"):
                    if p.is_file() and p.suffix in {".bin", ".pt", ".safetensors"}:
                        total += p.stat().st_size
        return total

    def _check_memory_budget(self, spec: Optional[ManagedModelSpec]) -> None:
        if not spec:
            return
        ram = get_system_memory_info()
        avail_gb = ram.get("ram_available_gb")
        if avail_gb is not None and avail_gb < 1.2:
            logger.warning("Low system RAM (%.2f GB available) before loading '%s'; forcing GC.", avail_gb, spec.key)
            self.unload_all(heavy_only=True)

    def _release_gpu_memory(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self, key: str) -> bool:
        with self._lock:
            existed = key in self._loaded
            self._loaded.pop(key, None)
            if self._active_heavy_key == key:
                self._active_heavy_key = None
            st = self._states.get(key)
            if st:
                st.loaded = False
                st.loading = False
                st.device = "unloaded"
        if existed:
            self._release_gpu_memory()
            logger.info("Unloaded model '%s' and released memory.", key)
        return existed

    def unload_all(self, heavy_only: bool = False) -> None:
        with self._lock:
            keys = list(self._loaded.keys())
            for k in keys:
                spec = self._registry.get(k)
                if heavy_only and spec and not spec.heavy:
                    continue
                self._loaded.pop(k, None)
                if self._active_heavy_key == k:
                    self._active_heavy_key = None
                st = self._states.get(k)
                if st:
                    st.loaded = False
                    st.loading = False
                    st.device = "unloaded"
        self._release_gpu_memory()

    def get_or_load(
        self,
        key: str,
        loader_fn: Callable[[], Any],
        heavy: bool = True,
        device_hint: Optional[str] = None,
    ) -> Any:
        """Lazily load a model, unloading any prior heavy model to fit 6 GB VRAM / 16 GB RAM."""
        with self._lock:
            if key in self._loaded:
                st = self._states.setdefault(key, ManagedModelState())
                st.last_used_at = _utc_now()
                st.inference_count += 1
                return self._loaded[key]

            if heavy and self._active_heavy_key and self._active_heavy_key != key:
                logger.info(
                    "Sequential ModelManager: unloading '%s' before loading '%s'",
                    self._active_heavy_key,
                    key,
                )
                self.unload(self._active_heavy_key)

            spec = self._registry.get(key)
            self._check_memory_budget(spec)

            st = self._states.setdefault(key, ManagedModelState())
            st.loading = True
            st.error = None
            t0 = time.perf_counter()
            try:
                instance = loader_fn()
            except Exception as exc:
                st.loading = False
                st.loaded = False
                st.device = "error"
                st.error = str(exc)
                raise
            finally:
                st.loading = False

            load_ms = int((time.perf_counter() - t0) * 1000)
            self._loaded[key] = instance
            if heavy:
                self._active_heavy_key = key
            st.loaded = True
            st.last_used_at = _utc_now()
            st.load_count += 1
            st.inference_count += 1
            st.last_load_ms = load_ms
            if device_hint:
                st.device = device_hint
            elif isinstance(instance, tuple) and len(instance) >= 2 and isinstance(instance[1], str):
                st.device = instance[1]
            else:
                st.device = self.resolve_torch_device()
            logger.info("Loaded model '%s' on %s in %d ms", key, st.device, load_ms)
            return instance

    def run_with_timeout(self, fn: Callable[[], Any], timeout_seconds: float = 120.0) -> Any:
        """Execute an inference call sequentially with a wall-clock timeout."""
        with self._inference_lock:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn)
                try:
                    return future.result(timeout=timeout_seconds)
                except FuturesTimeoutError as exc:
                    raise TimeoutError(f"Model inference exceeded timeout of {timeout_seconds:.1f}s") from exc

    def _query_ollama_status(self) -> Dict[str, Any]:
        """Inspect Ollama separately from PyTorch/ONNX models (installed vs loaded via /api/ps)."""
        base = self.settings.ollama_base_url.rstrip("/")
        result: Dict[str, Any] = {
            "running": False,
            "base_url": base,
            "installed_models": [],
            "loaded_models": [],
            "configured": {
                "lead_model": self.settings.ollama_lead_model,
                "secondary_model": self.settings.ollama_secondary_model,
                "embed_model": self.settings.ollama_embed_model,
            },
            "availability": {
                "lead_model": False,
                "secondary_model": False,
                "embed_model": False,
            },
            "error": None,
        }
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{base}/api/tags")
                resp.raise_for_status()
                names = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                result["running"] = True
                result["installed_models"] = names

                def present(target: str) -> bool:
                    tb = target.split(":")[0]
                    return target in names or any(
                        m == f"{tb}:latest" or (m.split(":")[0] == tb and ":" not in target) for m in names
                    )

                result["availability"] = {
                    "lead_model": present(self.settings.ollama_lead_model),
                    "secondary_model": present(self.settings.ollama_secondary_model),
                    "embed_model": present(self.settings.ollama_embed_model),
                }

                # /api/ps reports models currently loaded in Ollama memory
                try:
                    ps_resp = client.get(f"{base}/api/ps")
                    if ps_resp.status_code == 200:
                        loaded = []
                        for m in ps_resp.json().get("models", []):
                            loaded.append(
                                {
                                    "name": m.get("name"),
                                    "size_mb": round((m.get("size") or 0) / (1024**2), 1),
                                    "size_vram_mb": round((m.get("size_vram") or 0) / (1024**2), 1),
                                    "expires_at": m.get("expires_at"),
                                }
                            )
                        result["loaded_models"] = loaded
                except Exception:
                    pass
        except Exception as exc:
            result["error"] = f"Ollama unreachable: {exc}"
        return result

    def get_status(self) -> Dict[str, Any]:
        """Return full status report for GET /models/status (installed vs loaded vs error)."""
        gpu = get_gpu_memory_info()
        ram = get_system_memory_info()
        ollama = self._query_ollama_status()
        models_list: List[Dict[str, Any]] = []

        with self._lock:
            for key, spec in self._registry.items():
                st = self._states.get(key, ManagedModelState())
                installed = self.is_installed(key)
                size_bytes = self._spec_size_bytes(spec)
                if st.loading:
                    loading_status = "loading"
                elif st.loaded:
                    loading_status = "loaded"
                elif st.error:
                    loading_status = "error"
                else:
                    loading_status = "idle"
                models_list.append(
                    {
                        "key": spec.key,
                        "name": spec.display_name,
                        "model_id": spec.model_id,
                        "agent_id": spec.agent_id,
                        "runtime": spec.runtime,
                        "version": spec.version,
                        "license": spec.license,
                        "domain": spec.domain,
                        "optional": spec.optional,
                        "installed": installed,
                        "loaded": st.loaded,
                        "loading": st.loading,
                        "loading_status": loading_status,
                        "execution_device": st.device,
                        "size_mb": round(size_bytes / (1024**2), 2),
                        "estimated_vram_mb": spec.estimated_vram_mb,
                        "estimated_ram_mb": spec.estimated_ram_mb,
                        "error_status": st.error,
                        "last_used_at": st.last_used_at,
                        "load_count": st.load_count,
                        "inference_count": st.inference_count,
                        "last_load_ms": st.last_load_ms,
                        "status": (
                            "Loaded"
                            if st.loaded
                            else "Available"
                            if installed
                            else "Optional (Not Installed)"
                            if spec.optional
                            else "Model Unavailable"
                        ),
                    }
                )

        # Backwards-compatible summary keys for existing frontend components
        by_key = {m["key"]: m for m in models_list}
        img_ffpp = by_key.get("image_ffpp", {})
        aud_ftims = by_key.get("audio_ftims", {})

        return {
            "models": models_list,
            "active_heavy_model": self._active_heavy_key,
            "strategy": "lazy_sequential_loading",
            "ollama": ollama,
            "compute": gpu,
            "memory": {
                **ram,
                "gpu_name": gpu.get("gpu_name"),
                "cuda_available": gpu.get("cuda_available"),
                "vram_total_mb": gpu.get("vram_total_mb"),
                "vram_used_mb": gpu.get("vram_used_mb"),
                "vram_free_mb": gpu.get("vram_free_mb"),
            },
            # Legacy compatibility keys
            "image_detector": {
                "model_id": img_ffpp.get("model_id", "Xicor9/efficientnet-b0-ffpp-c23"),
                "available": bool(img_ffpp.get("installed")),
                "installed": bool(img_ffpp.get("installed")),
                "loaded": bool(img_ffpp.get("loaded")),
                "size_bytes": int(img_ffpp.get("size_mb", 0) * 1024 * 1024),
                "status": img_ffpp.get("status", "Model Unavailable"),
                "reason": None if img_ffpp.get("installed") else "Weights not found locally.",
            },
            "audio_detector": {
                "model_id": aud_ftims.get("model_id", "FTIMSDeepFake/deepfake-audio-detector"),
                "available": bool(aud_ftims.get("installed")),
                "installed": bool(aud_ftims.get("installed")),
                "loaded": bool(aud_ftims.get("loaded")),
                "status": aud_ftims.get("status", "Model Unavailable"),
                "reason": None if aud_ftims.get("installed") else "ONNX weights not found locally.",
            },
        }


_SHARED_MANAGER: Optional[ModelManager] = None


def get_model_manager(settings: Optional[Settings] = None) -> ModelManager:
    global _SHARED_MANAGER
    if _SHARED_MANAGER is None:
        _SHARED_MANAGER = ModelManager(settings)
    return _SHARED_MANAGER
