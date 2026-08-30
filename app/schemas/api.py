"""API request/response models (the HTTP boundary contract)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ImageOut(BaseModel):
    id: int
    filename: str
    subject: str | None = None
    category: str | None = None
    caption: str | None = None
    attributes: list[str] | None = None
    confidence: float | None = None
    status: str
    flagged_low_confidence: bool


class GuardVerdict(BaseModel):
    decision: str  # "accepted" | "rejected"
    reasons: list[str]


class RankedImage(BaseModel):
    image_id: int
    filename: str
    subject: str | None
    category: str | None
    similarity: float
    rank: int
    decision: str
    reasons: list[str]


class MatchResponse(BaseModel):
    """Result of GET /posts/{id}/images."""
    post_id: int
    post_title: str
    match: RankedImage | None = Field(
        default=None, description="Best accepted image, or null on 'no confident match'."
    )
    no_confident_match: bool
    explanation: str
    candidates: list[RankedImage]


class ReviewIn(BaseModel):
    image_id: int
    action: str = Field(pattern="^(approve|reject)$")
    reviewer: str = "anonymous"
    note: str | None = None


class ReviewOut(BaseModel):
    id: int
    post_id: int
    image_id: int
    action: str
    reviewer: str
    note: str | None
    created_at: str


class InspectResponse(BaseModel):
    """Explains WHY an image was selected or refused for a post."""
    post_id: int
    image_id: int
    similarity: float | None
    guard: GuardVerdict
    image: ImageOut


class JobOut(BaseModel):
    id: int
    kind: str
    status: str
    total: int
    processed: int
    failed: int
    flagged: int
    retries: int
    error: str | None = None


class CostSummary(BaseModel):
    total_cost_usd: float
    call_count: int
    by_operation: dict[str, float]
    budget_usd: float
    within_budget: bool
