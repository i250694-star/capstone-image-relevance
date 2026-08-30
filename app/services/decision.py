"""Decision service: rank candidates, run each through the mismatch guard,
persist suggestions, and produce the post→image answer (a confident match, or
an explained refusal). This is the logic layer the HTTP routes call into."""
from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Image, Post, Suggestion
from app.providers.base import EmbeddingProvider
from app.services import cost, matching
from app.services.guard import GuardFeatures, GuardVerdict, evaluate


def _subject_similarity(
    session: Session,
    provider: EmbeddingProvider,
    expected_subject: str | None,
    subjects: list[str],
) -> dict[str, float]:
    """cosine(expected_subject, each distinct candidate subject), one batch call."""
    if not expected_subject:
        return {}
    distinct = sorted({s for s in subjects if s})
    if not distinct:
        return {}
    result = provider.embed([expected_subject, *distinct])
    if result.usage is not None:
        cost.record_usage(session, result.usage)
    base = result.vectors[0]
    return {subj: matching.cosine(base, vec) for subj, vec in zip(distinct, result.vectors[1:])}


def _features(post: Post, image: Image, similarity: float, subj_sim: float | None) -> GuardFeatures:
    return GuardFeatures(
        caption_similarity=similarity,
        confidence=image.confidence,
        image_category=image.category,
        image_subject=image.subject,
        expected_category=post.expected_category,
        expected_subject=post.expected_subject,
        subject_similarity=subj_sim,
    )


def decide_for_post(session: Session, provider: EmbeddingProvider, post: Post) -> dict:
    """Rank all images for a post, guard each, persist suggestions, and return
    a MatchResponse-shaped dict (best accepted match, or an explained refusal)."""
    ranked = matching.rank_images_for_post(session, post)
    subj_sims = _subject_similarity(
        session, provider, post.expected_subject, [img.subject or "" for img, _ in ranked]
    )

    # Rewrite this post's suggestions (idempotent per post).
    session.execute(delete(Suggestion).where(Suggestion.post_id == post.id))

    candidates: list[dict] = []
    best_match: dict | None = None
    for rank, (image, similarity) in enumerate(ranked, start=1):
        verdict = evaluate(_features(post, image, similarity, subj_sims.get(image.subject or "")))
        session.add(
            Suggestion(
                post_id=post.id, image_id=image.id, rank=rank,
                similarity=similarity, decision=verdict.decision, reasons=verdict.reasons,
            )
        )
        row = {
            "image_id": image.id, "filename": image.filename, "subject": image.subject,
            "category": image.category, "similarity": round(similarity, 4), "rank": rank,
            "decision": verdict.decision, "reasons": verdict.reasons,
        }
        candidates.append(row)
        if verdict.accepted and best_match is None:
            best_match = row  # ranked desc, so first accepted is the best
    session.flush()

    if best_match is not None:
        explanation = (
            f"Selected '{best_match['subject']}' ({best_match['filename']}): similarity "
            f"{best_match['similarity']:.3f} cleared all guard checks."
        )
        return {
            "post_id": post.id, "post_title": post.title, "match": best_match,
            "no_confident_match": False, "explanation": explanation, "candidates": candidates,
        }

    # Nothing cleared the guard — refuse, and say why the best candidate failed.
    if candidates:
        top = candidates[0]
        why = " ".join(top["reasons"]) or "no candidate met the confidence bar."
        explanation = (
            f"No confident match. Best candidate '{top['subject']}' "
            f"({top['filename']}) was rejected: {why}"
        )
    else:
        explanation = "No confident match: no images have been embedded yet."
    return {
        "post_id": post.id, "post_title": post.title, "match": None,
        "no_confident_match": True, "explanation": explanation, "candidates": candidates,
    }


def inspect_pair(session: Session, provider: EmbeddingProvider, post: Post, image: Image) -> dict:
    """Explain WHY one specific image is selected or refused for a post.
    Powers the 'force the wolf as a candidate' probe."""
    settings = get_settings()
    post_vec = session.scalar(
        select(matching.Embedding.vector).where(
            matching.Embedding.owner_type == "post", matching.Embedding.owner_id == post.id
        )
    )
    img_vec = session.scalar(
        select(matching.Embedding.vector).where(
            matching.Embedding.owner_type == "image", matching.Embedding.owner_id == image.id
        )
    )
    similarity = matching.cosine(post_vec, img_vec) if (post_vec and img_vec) else 0.0
    subj_sims = _subject_similarity(session, provider, post.expected_subject, [image.subject or ""])
    verdict: GuardVerdict = evaluate(
        _features(post, image, similarity, subj_sims.get(image.subject or "")), settings
    )
    return {"similarity": round(similarity, 4), "verdict": verdict}
