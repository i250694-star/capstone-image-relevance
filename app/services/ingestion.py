"""Ingestion service: turn a raw vision response into trusted, validated image
metadata. This is where the 'never trust invalid model output' rule is enforced
and low-confidence results are flagged rather than accepted."""
from __future__ import annotations

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Image, Tag
from app.providers.base import VisionResult
from app.schemas.vision import ImageTags


class InvalidVisionOutput(ValueError):
    """Raised when a vision response fails schema validation (triggers retry)."""


def validate_vision(result: VisionResult) -> ImageTags:
    try:
        return ImageTags.model_validate(result.raw)
    except ValidationError as exc:
        raise InvalidVisionOutput(str(exc)) from exc


def apply_tags(session: Session, image: Image, tags: ImageTags) -> Image:
    """Persist validated metadata to an image (idempotent: re-running replaces
    the derived tag rows rather than duplicating them)."""
    settings = get_settings()

    image.subject = tags.subject
    image.category = tags.category
    image.caption = tags.caption
    image.attributes = tags.attributes
    image.confidence = tags.confidence
    image.raw_vision = tags.model_dump()

    low_conf = tags.confidence < settings.guard_low_confidence_threshold
    image.flagged_low_confidence = low_conf
    # Low-confidence classifications are flagged for review, not silently trusted.
    image.status = "flagged" if low_conf else "tagged"

    # Rebuild the normalized tag rows (subject + attributes), deduped.
    image.tags.clear()
    session.flush()
    seen: set[str] = set()
    for value in [tags.subject, *tags.attributes]:
        v = value.strip().lower()
        if v and v not in seen:
            seen.add(v)
            image.tags.append(Tag(value=v))

    session.flush()
    return image


def get_or_create_image(session: Session, filename: str, source_url: str | None = None) -> Image:
    image = session.scalar(select(Image).where(Image.filename == filename))
    if image is None:
        image = Image(filename=filename, source_url=source_url)
        session.add(image)
        session.flush()
    return image
