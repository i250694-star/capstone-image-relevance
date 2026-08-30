"""Embedding providers: local fastembed (offline, deterministic — the default,
so matching/eval reproduce with no API key) and Gemini embeddings (cloud)."""
from __future__ import annotations

from app.core.config import Settings
from app.providers import pricing
from app.providers.base import EmbeddingResult, Usage


class LocalEmbeddingProvider:
    """fastembed / ONNX. No API key, offline, deterministic across runs."""

    name = "local"

    def __init__(self, settings: Settings):
        from fastembed import TextEmbedding  # lazy: heavy import only when used

        self._model_name = settings.local_embedding_model
        self._model = TextEmbedding(model_name=self._model_name)
        # Probe the dimensionality once.
        probe = next(iter(self._model.embed(["dimension probe"])))
        self.dim = int(len(probe))

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors = [v.tolist() for v in self._model.embed(texts)]
        usage = Usage(
            "local", self._model_name, "embedding",
            input_units=sum(len(t.split()) for t in texts), cost_usd=pricing.ZERO,
        )
        return EmbeddingResult(vectors=vectors, dim=self.dim, usage=usage)


class GeminiEmbeddingProvider:
    name = "gemini"

    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for EMBEDDING_PROVIDER=gemini")
        from google import genai

        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_embedding_model
        self.dim = 768  # text-embedding-004

    def embed(self, texts: list[str]) -> EmbeddingResult:
        from google.genai import types

        resp = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
        )
        vectors = [list(e.values) for e in resp.embeddings]
        approx_tokens = sum(len(t.split()) for t in texts)
        usage = Usage(
            "gemini", self._model, "embedding",
            input_units=approx_tokens, cost_usd=pricing.gemini_embed_cost(approx_tokens),
        )
        return EmbeddingResult(vectors=vectors, dim=len(vectors[0]) if vectors else self.dim, usage=usage)


def build_embedding_provider(settings: Settings):
    provider = settings.embedding_provider.lower()
    if provider == "local":
        return LocalEmbeddingProvider(settings)
    if provider == "gemini":
        return GeminiEmbeddingProvider(settings)
    raise ValueError(f"unknown EMBEDDING_PROVIDER '{settings.embedding_provider}'")
