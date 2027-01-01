"""Local Ollama client for EVIDENTRA AI (Qwen3.5 4B, Gemma3, Nomic Embed Text).

Features:
- Disables hidden thinking tokens (`think: false`) for qwen3* models to prevent timeouts on 6 GB VRAM / 16 GB RAM.
- Provides controlled fallback from primary model (`qwen3.5:4b`) to secondary model (`gemma3:latest`).
- Reports live loaded models via `/api/ps` without pulling or downloading anything automatically.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class OllamaServiceError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


class OllamaModelNotFoundError(OllamaServiceError):
    """Raised when a requested Ollama model tag is not installed locally."""


class OllamaService:
    """Thin resilient HTTP client for local Ollama inference and embeddings."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self.timeout = float(self.settings.ollama_timeout_seconds)

    def check_health(self) -> Dict[str, Any]:
        """Return whether Ollama is running, installed models, and currently loaded models."""
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                loaded_models: List[Dict[str, Any]] = []
                try:
                    ps_resp = client.get(f"{self.base_url}/api/ps")
                    if ps_resp.status_code == 200:
                        for lm in ps_resp.json().get("models", []):
                            size_b = int(lm.get("size") or 0)
                            loaded_models.append(
                                {
                                    "name": lm.get("name", ""),
                                    "size_mb": round(size_b / (1024**2), 1),
                                }
                            )
                except Exception:
                    pass
        except Exception as exc:
            return {
                "running": False,
                "base_url": self.base_url,
                "installed_models": [],
                "loaded_models": [],
                "error": f"Ollama unreachable: {exc}",
            }

        models = payload.get("models", [])
        names = [m.get("name", "") for m in models if m.get("name")]
        return {
            "running": True,
            "base_url": self.base_url,
            "installed_models": names,
            "loaded_models": loaded_models,
            "configured": {
                "lead_model": self.settings.ollama_lead_model,
                "secondary_model": self.settings.ollama_secondary_model,
                "embed_model": self.settings.ollama_embed_model,
            },
            "availability": {
                "lead_model": self._is_model_present(self.settings.ollama_lead_model, names),
                "secondary_model": self._is_model_present(self.settings.ollama_secondary_model, names),
                "embed_model": self._is_model_present(self.settings.ollama_embed_model, names),
            },
            "error": None,
        }

    @staticmethod
    def _is_model_present(target: str, installed: List[str]) -> bool:
        if target in installed:
            return True
        target_base = target.split(":")[0]
        return any(
            m == target
            or m == f"{target_base}:latest"
            or (m.split(":")[0] == target_base and ":" not in target)
            for m in installed
        )

    def ensure_model_available(self, model_name: str) -> None:
        health = self.check_health()
        if not health["running"]:
            raise OllamaServiceError(health["error"] or "Ollama server is not running")
        if not self._is_model_present(model_name, health["installed_models"]):
            raise OllamaModelNotFoundError(
                f"Ollama model '{model_name}' is not installed locally. "
                f"Installed: {health['installed_models']}. Run `ollama pull {model_name}` if needed."
            )

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.1,
        format_json: bool = False,
        keep_alive: str = "2m",
        num_predict: int = 384,
        timeout: Optional[float] = None,
    ) -> str:
        """Call local Ollama /api/generate with explicit model, bounded output & 16GB-friendly keep_alive."""
        target_model = model or self.settings.ollama_lead_model
        self.ensure_model_available(target_model)

        body: Dict[str, Any] = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        # Avoid runaway hidden thinking-token generation on Qwen 3 / 3.5 local 4B models
        if "qwen3" in target_model.lower():
            body["think"] = False
        if system:
            body["system"] = system
        if format_json:
            body["format"] = "json"

        req_timeout = float(timeout if timeout is not None else self.timeout)
        try:
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=body)
                if resp.status_code == 404:
                    raise OllamaModelNotFoundError(f"Model '{target_model}' not found in Ollama.")
                resp.raise_for_status()
                data = resp.json()
                return str(data.get("response", "")).strip()
        except OllamaServiceError:
            raise
        except Exception as exc:
            raise OllamaServiceError(f"Ollama generation failed for '{target_model}': {exc}") from exc

    def generate_with_fallback(
        self,
        prompt: str,
        primary_model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.1,
        num_predict: int = 384,
        timeout: Optional[float] = None,
    ) -> Tuple[str, Optional[str], List[str]]:
        """Try primary local Ollama model, then controlled fallback to secondary model.

        Returns (text, model_used, errors_encountered).
        """
        primary = primary_model or self.settings.ollama_lead_model
        secondary = fallback_model or self.settings.ollama_secondary_model
        errors: List[str] = []

        candidates = [primary]
        if secondary and secondary != primary:
            candidates.append(secondary)

        # Shorter per-model timeout when a fallback exists so requests never hang needlessly
        eff_timeout = float(timeout if timeout is not None else min(self.timeout, 45.0))
        for m in candidates:
            try:
                text = self.generate(
                    prompt=prompt,
                    model=m,
                    system=system,
                    temperature=temperature,
                    num_predict=num_predict,
                    timeout=eff_timeout,
                )
                if text:
                    return text, m, errors
                errors.append(f"Model '{m}' returned an empty response.")
            except Exception as exc:
                errors.append(f"{m}: {exc}")
                logger.warning("Ollama generation failed on '%s': %s", m, exc)
        return "", None, errors

    def generate_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        num_predict: int = 384,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        raw = self.generate(
            prompt=prompt,
            model=model,
            system=system,
            temperature=0.0,
            format_json=True,
            num_predict=num_predict,
            timeout=timeout,
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaServiceError(f"Ollama returned non-JSON payload: {exc}") from exc

    def embed(self, texts: List[str], model: Optional[str] = None) -> List[List[float]]:
        """Generate dense embeddings using local Ollama (nomic-embed-text)."""
        target_model = model or self.settings.ollama_embed_model
        if not texts:
            return []
        self.ensure_model_available(target_model)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": target_model, "input": texts, "keep_alive": "2m"},
                )
                if resp.status_code == 404:
                    vectors: List[List[float]] = []
                    for text in texts:
                        r2 = client.post(
                            f"{self.base_url}/api/embeddings",
                            json={"model": target_model, "prompt": text, "keep_alive": "2m"},
                        )
                        r2.raise_for_status()
                        vectors.append(r2.json()["embedding"])
                    return vectors
                resp.raise_for_status()
                data = resp.json()
                if "embeddings" in data:
                    return data["embeddings"]
                if "embedding" in data:
                    return [data["embedding"]]
                raise OllamaServiceError("Unexpected embedding response format from Ollama.")
        except OllamaServiceError:
            raise
        except Exception as exc:
            raise OllamaServiceError(f"Ollama embedding failed for '{target_model}': {exc}") from exc
