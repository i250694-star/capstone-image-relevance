"""Mismatch-guard unit tests. The guard is pure, so we assert each veto path
independently with explicit thresholds (no DB, no model)."""
from app.core.config import Settings
from app.services.guard import GuardFeatures, evaluate

S = Settings(
    guard_similarity_threshold=0.62,
    guard_low_confidence_threshold=0.55,
    guard_subject_threshold=0.60,
)


def test_accepts_confident_on_subject_match():
    v = evaluate(GuardFeatures(
        caption_similarity=0.75, confidence=0.94,
        image_category="animal", image_subject="red fox",
        expected_category="animal", expected_subject="red fox",
        subject_similarity=1.0,
    ), S)
    assert v.accepted and v.reasons == []


def test_rejects_wolf_on_fox_post_by_subject():
    # The hero case: same category, similar-looking, but the WRONG animal.
    v = evaluate(GuardFeatures(
        caption_similarity=0.66, confidence=0.93,
        image_category="animal", image_subject="gray wolf",
        expected_category="animal", expected_subject="red fox",
        subject_similarity=0.58,   # below 0.60 -> subject mismatch
    ), S)
    assert not v.accepted
    assert any("subject mismatch" in r.lower() for r in v.reasons)


def test_rejects_below_similarity_threshold():
    v = evaluate(GuardFeatures(
        caption_similarity=0.40, confidence=0.9,
        image_category="animal", image_subject="red fox",
        expected_category="animal", expected_subject="red fox", subject_similarity=1.0,
    ), S)
    assert not v.accepted
    assert any("below threshold" in r.lower() for r in v.reasons)


def test_rejects_low_confidence_image():
    v = evaluate(GuardFeatures(
        caption_similarity=0.8, confidence=0.42,
        image_category="animal", image_subject="tabby cat",
        expected_category="animal", expected_subject="tabby cat", subject_similarity=1.0,
    ), S)
    assert not v.accepted
    assert any("confidence" in r.lower() for r in v.reasons)


def test_rejects_category_mismatch():
    v = evaluate(GuardFeatures(
        caption_similarity=0.7, confidence=0.9,
        image_category="vehicle", image_subject="sports car",
        expected_category="animal", expected_subject="red fox", subject_similarity=0.1,
    ), S)
    assert not v.accepted
    assert any("category mismatch" in r.lower() for r in v.reasons)
