"""Application settings, loaded from environment / .env (never hard-coded secrets)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Database
    database_url: str = "postgresql+psycopg://relevance:relevance@localhost:5432/relevance"

    # Vision provider: gemini | ollama | fixture
    vision_provider: str = "fixture"
    gemini_api_key: str | None = None
    gemini_vision_model: str = "gemini-2.0-flash"
    ollama_host: str = "http://localhost:11434"
    ollama_vision_model: str = "llava"

    # Embedding provider: local | gemini
    embedding_provider: str = "local"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    gemini_embedding_model: str = "text-embedding-004"

    # Mismatch guard thresholds (tuned on the labeled eval set)
    guard_similarity_threshold: float = 0.62
    guard_low_confidence_threshold: float = 0.55
    guard_subject_threshold: float = 0.60
    guard_margin_threshold: float = 0.03

    # Batch job / budget
    batch_max_retries: int = 3
    batch_retry_base_delay: float = 0.5
    cost_budget_usd: float = 1.00


@lru_cache
def get_settings() -> Settings:
    return Settings()
