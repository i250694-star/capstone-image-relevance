"""Semantic matching: embed image captions + post text into one vector space
and rank images for a post by cosine similarity. At ~50 images we compute
similarity in-process with numpy (pgvector is unnecessary at this scale)."""
from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Embedding, Image, Post
from app.providers.base import EmbeddingProvider
from app.services import cost


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def upsert_embedding(
    session: Session,
    provider: EmbeddingProvider,
    owner_type: str,
    owner_id: int,
    text: str,
    *,
    job_id: int | None = None,
) -> Embedding:
    result = provider.embed([text])
    vector = result.vectors[0]
    if result.usage is not None:
        cost.record_usage(session, result.usage, job_id=job_id)

    row = session.scalar(
        select(Embedding).where(
            Embedding.owner_type == owner_type, Embedding.owner_id == owner_id
        )
    )
    if row is None:
        row = Embedding(owner_type=owner_type, owner_id=owner_id)
        session.add(row)
    row.model = provider.name
    row.dim = result.dim
    row.vector = vector
    session.flush()
    return row


def _embedding_map(session: Session, owner_type: str) -> dict[int, list[float]]:
    rows = session.execute(
        select(Embedding.owner_id, Embedding.vector).where(Embedding.owner_type == owner_type)
    ).all()
    return {owner_id: vec for owner_id, vec in rows}


def rank_images_for_post(session: Session, post: Post) -> list[tuple[Image, float]]:
    """Return (image, similarity) pairs, most similar first."""
    post_vec = session.scalar(
        select(Embedding.vector).where(
            Embedding.owner_type == "post", Embedding.owner_id == post.id
        )
    )
    if post_vec is None:
        return []

    image_vecs = _embedding_map(session, "image")
    if not image_vecs:
        return []

    images = {
        img.id: img
        for img in session.scalars(select(Image).where(Image.id.in_(image_vecs.keys())))
    }
    scored = [
        (images[img_id], cosine(post_vec, vec))
        for img_id, vec in image_vecs.items()
        if img_id in images
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
