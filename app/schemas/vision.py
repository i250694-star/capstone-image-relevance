"""The vision-output contract. Every vision model response is validated against
this before the app trusts it — invalid responses are retried or flagged, never
silently accepted (Requirement: 'Never trust invalid model output')."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

# Bounded label space keeps the corpus checkable by eye and the guard's
# category cross-check meaningful. Extend as the corpus grows.
ALLOWED_CATEGORIES = {
    "animal",
    "landscape",
    "food",
    "architecture",
    "plant",
    "vehicle",
    "person",
    "object",
}


class ImageTags(BaseModel):
    """Structured metadata a vision model must produce for one image."""

    model_config = {"extra": "forbid"}

    subject: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=120)
    attributes: list[str] = Field(default_factory=list, max_length=12)
    caption: str = Field(min_length=3, max_length=400)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"category '{v}' not in allowed set {sorted(ALLOWED_CATEGORIES)}"
            )
        return v

    @field_validator("subject")
    @classmethod
    def _clean_subject(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("attributes")
    @classmethod
    def _clean_attributes(cls, v: list[str]) -> list[str]:
        return [a.strip().lower() for a in v if a and a.strip()]


# JSON Schema handed to Gemini structured-output so the model returns
# schema-conforming JSON directly rather than prose.
VISION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "category": {"type": "string", "enum": sorted(ALLOWED_CATEGORIES)},
        "attributes": {"type": "array", "items": {"type": "string"}},
        "caption": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["subject", "category", "attributes", "caption", "confidence"],
}
