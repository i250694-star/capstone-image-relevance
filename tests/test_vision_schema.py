"""Schema validation tests: the vision-output contract must reject bad model
output so the 'never trust invalid output' rule holds."""
import pytest
from pydantic import ValidationError

from app.schemas.vision import ImageTags


def test_valid_tags_parse_and_normalize():
    tags = ImageTags.model_validate({
        "subject": "  Red Fox ",
        "category": "Animal",
        "attributes": ["Orange Fur", " wild "],
        "caption": "A red fox in a forest.",
        "confidence": 0.94,
    })
    assert tags.subject == "red fox"          # trimmed + lowercased
    assert tags.category == "animal"
    assert tags.attributes == ["orange fur", "wild"]


def test_rejects_unknown_category():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "dragon", "category": "mythical",
            "attributes": [], "caption": "A dragon.", "confidence": 0.9,
        })


def test_rejects_confidence_out_of_range():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "fox", "category": "animal",
            "attributes": [], "caption": "A fox.", "confidence": 1.5,
        })


def test_rejects_missing_required_field():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "fox", "category": "animal", "attributes": [], "caption": "A fox.",
        })  # missing required 'confidence'


def test_rejects_extra_field():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "fox", "category": "animal", "attributes": [],
            "caption": "A fox.", "confidence": 0.9, "hallucinated": "x",
        })
