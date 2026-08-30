"""Provider interfaces + usage/cost value objects shared by vision and embeddings."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Usage:
    """What one AI call consumed and (estimated) cost. Logged per call."""
    provider: str
    model: str
    operation: str  # "vision" | "embedding"
    input_units: int = 0   # tokens, or images for vision
    output_units: int = 0
    cost_usd: float = 0.0


@dataclass
class VisionResult:
    raw: dict           # unvalidated model output — service validates against ImageTags
    usage: Usage


@dataclass
class EmbeddingResult:
    vectors: list[list[float]]
    dim: int
    usage: Usage = field(default=None)  # type: ignore[assignment]


class VisionProvider(Protocol):
    name: str

    def classify(self, image_path: str, filename: str) -> VisionResult: ...


class EmbeddingProvider(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> EmbeddingResult: ...
