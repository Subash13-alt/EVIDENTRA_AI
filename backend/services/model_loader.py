"""Hardware detection and backward-compatible facade over central ModelManager."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from app.config import Settings, get_settings
from services.model_manager import (
    ModelManager,
    get_gpu_memory_info,
    get_model_manager,
    get_system_memory_info,
)


def detect_compute_environment() -> Dict[str, Any]:
    """Detect PyTorch device, NVIDIA CUDA availability, VRAM, RAM, and ONNX providers."""
    info = get_gpu_memory_info()
    info.update(get_system_memory_info())
    return info


class ModelLoader:
    """Backward-compatible wrapper delegating all caching/unloading to ModelManager."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.manager: ModelManager = get_model_manager(self.settings)

    def resolve_torch_device(self) -> str:
        return self.manager.resolve_torch_device()

    def resolve_onnx_providers(self) -> list[str]:
        return self.manager.resolve_onnx_providers()

    def get_or_load(self, key: str, loader_fn: Callable[[], Any], heavy: bool = True) -> Any:
        return self.manager.get_or_load(key, loader_fn, heavy=heavy)

    def unload(self, key: str) -> None:
        self.manager.unload(key)

    def unload_all(self) -> None:
        self.manager.unload_all()


_SHARED_LOADER: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    global _SHARED_LOADER
    if _SHARED_LOADER is None:
        _SHARED_LOADER = ModelLoader()
    return _SHARED_LOADER
