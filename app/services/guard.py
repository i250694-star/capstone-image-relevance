"""The mismatch guard — the production-critical decision core.

It answers one question: 'is this recommended image actually good enough for
this post?' by combining three independent signals, each of which can veto:

  1. Semantic similarity   — is the caption close enough to the post text?
  2. Classification trust   — did the vision model classify the image confidently?
  3. Subject / category fit — is it the *right* thing, not just a similar-looking
                              one? (This is what rejects the wolf on a fox post,
                              even though wolf and fox are both high-similarity
                              forest animals.)

The guard is pure and side-effect free so it can be unit-tested in isolation and
its thresholds tuned against the labeled eval set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import Settings, get_settings


@dataclass
class GuardFeatures:
    """Everything the guard needs, pre-computed by the caller."""
    caption_similarity: float
    confidence: float | None = None
    image_category: str | None = None
    image_subject: str | None = None
    expected_category: str | None = None
    expected_subject: str | None = None
    # cosine(expected_subject, image_subject); None when the post has no
    # editorial expected_subject to cross-check against.
    subject_similarity: float | None = None


@dataclass
class GuardVerdict:
    decision: str  # "accepted" | "rejected"
    reasons: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.decision == "accepted"


def evaluate(features: GuardFeatures, settings: Settings | None = None) -> GuardVerdict:
    settings = settings or get_settings()
    reasons: list[str] = []

    # 1. Semantic similarity floor.
    if features.caption_similarity < settings.guard_similarity_threshold:
        reasons.append(
            f"Similarity {features.caption_similarity:.3f} below threshold "
            f"{settings.guard_similarity_threshold:.2f}: subjects don't match closely enough."
        )

    # 2. Don't trust a shaky classification.
    if features.confidence is not None and features.confidence < settings.guard_low_confidence_threshold:
        reasons.append(
            f"Image classification confidence {features.confidence:.2f} below "
            f"{settings.guard_low_confidence_threshold:.2f}: metadata not trustworthy."
        )

    # 3a. Category cross-check.
    if (
        features.expected_category
        and features.image_category
        and features.image_category != features.expected_category
    ):
        reasons.append(
            f"Category mismatch: expected {features.expected_category}, "
            f"detected {features.image_category}."
        )

    # 3b. Subject cross-check — the fox/wolf tripwire. Same category, wrong thing.
    if (
        features.expected_subject
        and features.subject_similarity is not None
        and features.subject_similarity < settings.guard_subject_threshold
    ):
        cat = features.image_category or "item"
        reasons.append(
            f"{cat.capitalize()} subject mismatch: expected '{features.expected_subject}', "
            f"detected '{features.image_subject}' "
            f"(subject similarity {features.subject_similarity:.3f} < "
            f"{settings.guard_subject_threshold:.2f})."
        )

    return GuardVerdict(decision="rejected" if reasons else "accepted", reasons=reasons)
