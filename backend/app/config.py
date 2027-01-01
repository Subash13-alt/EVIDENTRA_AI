"""Application configuration for EVIDENTRA AI."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # Fallback if pydantic-settings is not yet installed
    BaseSettings = BaseModel  # type: ignore[misc,assignment]
    SettingsConfigDict = dict  # type: ignore[misc,assignment]
    _HAS_PYDANTIC_SETTINGS = False


BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_into_env(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


class Settings(BaseSettings):
    """Central runtime settings loaded from environment and .env."""

    if _HAS_PYDANTIC_SETTINGS:
        model_config = SettingsConfigDict(
            env_file=str(BACKEND_ROOT / ".env"),
            env_file_encoding="utf-8",
            extra="ignore",
        )

    def __init__(self, **values):
        if not _HAS_PYDANTIC_SETTINGS:
            _load_dotenv_into_env(BACKEND_ROOT / ".env")
            for name, field in self.__class__.model_fields.items():
                env_key = field.alias or name
                if name not in values and env_key not in values and env_key in os.environ:
                    values[env_key] = os.environ[env_key]
        super().__init__(**values)

    app_name: str = Field(default="EVIDENTRA AI", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    max_upload_mb: int = Field(default=100, alias="MAX_UPLOAD_MB")

    # Ollama settings
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_lead_model: str = Field(default="qwen3.5:4b", alias="OLLAMA_LEAD_MODEL")
    ollama_secondary_model: str = Field(default="gemma3:latest", alias="OLLAMA_SECONDARY_MODEL")
    ollama_embed_model: str = Field(default="nomic-embed-text:latest", alias="OLLAMA_EMBED_MODEL")
    ollama_timeout_seconds: float = Field(default=60.0, alias="OLLAMA_TIMEOUT_SECONDS")

    # Compute settings
    device_preference: str = Field(default="auto", alias="DEVICE_PREFERENCE")
    onnx_providers: str = Field(default="auto", alias="ONNX_PROVIDERS")
    video_sample_fps: float = Field(default=1.0, alias="VIDEO_SAMPLE_FPS")
    video_max_frames: int = Field(default=16, alias="VIDEO_MAX_FRAMES")

    # Optional binaries
    exiftool_path: str = Field(default="", alias="EXIFTOOL_PATH")
    tesseract_cmd: str = Field(default="", alias="TESSERACT_CMD")
    ffprobe_path: str = Field(default="", alias="FFPROBE_PATH")
    ffmpeg_path: str = Field(default="", alias="FFMPEG_PATH")

    # Storage paths
    database_path: str = Field(default="evidentra.db", alias="DATABASE_PATH")

    @property
    def backend_dir(self) -> Path:
        return BACKEND_ROOT

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def db_file(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def uploads_dir(self) -> Path:
        return BACKEND_ROOT / "uploads"

    @property
    def models_dir(self) -> Path:
        return BACKEND_ROOT / "models"

    @property
    def datasets_dir(self) -> Path:
        return BACKEND_ROOT / "datasets"

    @property
    def knowledge_base_dir(self) -> Path:
        return BACKEND_ROOT / "knowledge_base"

    @property
    def reports_dir(self) -> Path:
        return BACKEND_ROOT / "reports"

    def ensure_directories(self) -> None:
        for sub in [
            self.uploads_dir / "images",
            self.uploads_dir / "videos",
            self.uploads_dir / "audios",
            self.uploads_dir / "documents",
            self.uploads_dir / "temporary",
            self.uploads_dir / "artifacts",
            self.reports_dir / "json",
            self.reports_dir / "pdf",
            self.models_dir / "image",
            self.models_dir / "audio",
            self.knowledge_base_dir / "documents",
            self.knowledge_base_dir / "processed",
            self.knowledge_base_dir / "embeddings",
            self.knowledge_base_dir / "faiss_index",
            self.knowledge_base_dir / "bm25_index",
        ]:
            os.makedirs(sub, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
