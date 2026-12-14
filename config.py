"""Application configuration and environment variable management.

Loads settings from `.env` (via python-dotenv) and OS environment variables.
Sensitive credentials such as API keys are excluded from string representations
and never exposed in logs or UI output.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load `.env` from the project root if present without overriding existing env vars
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

INSUFFICIENT_INFO_RESPONSE = (
    "I couldn't find sufficient information in the uploaded documents to answer this question."
)


def _get_env_str(key: str, default: str = "") -> str:
    """Read a string setting from environment variables, falling back cleanly."""
    value = os.getenv(key)
    if value is not None:
        return value.strip()
    return default


def _get_env_int(key: str, default: int, minimum: int = 1) -> int:
    """Read an integer setting from environment variables with bounds safety."""
    raw = _get_env_str(key)
    if not raw:
        return default
    try:
        parsed = int(raw)
        return max(minimum, parsed)
    except ValueError:
        return default


def _get_env_float(
    key: str,
    default: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """Read a float setting from environment variables with bounds safety."""
    raw = _get_env_str(key)
    if not raw:
        return default
    try:
        parsed = float(raw)
        return min(maximum, max(minimum, parsed))
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration container for the Intelligent Document Assistant."""

    llm_provider: str = "openai"
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-2.5-flash"

    embedding_model_name: str = "all-MiniLM-L6-v2"

    chunk_size: int = 800
    chunk_overlap: int = 150
    max_file_size_mb: int = 20
    max_files_per_upload: int = 20

    top_k_results: int = 4
    min_similarity_score: float = 0.25
    llm_temperature: float = 0.1
    llm_max_tokens: int = 800

    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")
    insufficient_info_message: str = INSUFFICIENT_INFO_RESPONSE

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum permitted file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def normalized_provider(self) -> str:
        """Return validated lowercase LLM provider identifier."""
        provider = self.llm_provider.lower().strip()
        return provider if provider in {"openai", "gemini"} else "openai"

    def active_api_key(self, provider: Optional[str] = None) -> str:
        """Return the API key for the requested or configured provider."""
        target = (provider or self.normalized_provider).lower().strip()
        if target == "gemini":
            return self.gemini_api_key
        return self.openai_api_key

    def active_model(self, provider: Optional[str] = None) -> str:
        """Return the model name for the requested or configured provider."""
        target = (provider or self.normalized_provider).lower().strip()
        if target == "gemini":
            return self.gemini_model
        return self.openai_model

    def has_llm_credentials(self, provider: Optional[str] = None) -> bool:
        """Check whether a non-empty API key is configured for the target provider."""
        return bool(self.active_api_key(provider))


def load_config() -> AppConfig:
    """Build an AppConfig instance from current environment variables."""
    chunk_size = _get_env_int("CHUNK_SIZE", 800, minimum=100)
    raw_overlap = _get_env_int("CHUNK_OVERLAP", 150, minimum=0)
    chunk_overlap = min(raw_overlap, max(0, chunk_size - 50))

    provider = _get_env_str("LLM_PROVIDER", "openai").lower()
    if provider not in {"openai", "gemini"}:
        provider = "openai"

    return AppConfig(
        llm_provider=provider,
        openai_api_key=_get_env_str("OPENAI_API_KEY", ""),
        openai_model=_get_env_str("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        gemini_api_key=_get_env_str("GEMINI_API_KEY", ""),
        gemini_model=_get_env_str("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash",
        embedding_model_name=(
            _get_env_str("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
            or "all-MiniLM-L6-v2"
        ),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_file_size_mb=_get_env_int("MAX_FILE_SIZE_MB", 20, minimum=1),
        max_files_per_upload=_get_env_int("MAX_FILES_PER_UPLOAD", 20, minimum=1),
        top_k_results=_get_env_int("TOP_K_RESULTS", 4, minimum=1),
        min_similarity_score=_get_env_float(
            "MIN_SIMILARITY_SCORE", 0.25, minimum=0.0, maximum=1.0
        ),
        llm_temperature=_get_env_float(
            "LLM_TEMPERATURE", 0.1, minimum=0.0, maximum=2.0
        ),
        llm_max_tokens=_get_env_int("LLM_MAX_TOKENS", 800, minimum=64),
    )
