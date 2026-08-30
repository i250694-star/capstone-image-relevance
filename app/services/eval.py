"""Evaluation: measure top-1 precision on a hand-labeled set. Top-1 precision =
the share of labeled posts whose FIRST guard-approved image is the correct one.
This is the headline quality number reported in the README."""
from __future__ import annotations

import json
import os

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Image, Post
from app.providers.base import EmbeddingProvider
from app.services import decision

EVAL_LABELS_PATH = "data/eval_labels.json"


def load_labels(path: str = EVAL_LABELS_PATH) -> dict[str, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"eval labels not found at {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_eval(session: Session, provider: EmbeddingProvider, path: str = EVAL_LABELS_PATH) -> dict:
    labels = load_labels(path)
    results = []
    correct = 0

    for slug, expected_filename in labels.items():
        post = session.scalar(select(Post).where(Post.slug == slug))
        if post is None:
            results.append({"slug": slug, "status": "post_missing"})
            continue

        outcome = decision.decide_for_post(session, provider, post)
        predicted = outcome["match"]["filename"] if outcome["match"] else None
        is_correct = predicted == expected_filename
        correct += int(is_correct)
        results.append({
            "slug": slug,
            "expected": expected_filename,
            "predicted": predicted,
            "correct": is_correct,
            "refused": outcome["no_confident_match"],
        })

    total = len([r for r in results if "correct" in r])
    precision = round(correct / total, 4) if total else 0.0
    session.commit()
    return {
        "top1_precision": precision,
        "correct": correct,
        "total": total,
        "results": results,
    }
