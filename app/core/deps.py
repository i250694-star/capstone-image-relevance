"""Shared dependencies. The embedding provider is expensive to construct
(loads an ONNX model), so it is built once and reused across requests."""
from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.providers.base import EmbeddingProvider
from app.providers.embeddings import build_embedding_provider


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    return build_embedding_provider(get_settings())
