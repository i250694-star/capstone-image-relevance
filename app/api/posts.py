"""Post → image matching + inspection endpoints (the HTTP boundary).
Validation errors surface as clean 4xx, never a 500."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_embedding_provider
from app.db.database import get_session
from app.db.models import Image, Post
from app.providers.base import EmbeddingProvider
from app.schemas.api import ImageOut, InspectResponse, MatchResponse
from app.services import decision

router = APIRouter(prefix="/posts", tags=["matching"])


def _get_post(session: Session, post_id: int) -> Post:
    post = session.get(Post, post_id)
    if post is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    return post


@router.get("/{post_id}/images", response_model=MatchResponse)
def images_for_post(
    post_id: int,
    session: Session = Depends(get_session),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> MatchResponse:
    """Ranked image suggestions for a post, guarded. Returns the best confident
    match, or a 'no confident match' with reasons."""
    post = _get_post(session, post_id)
    result = decision.decide_for_post(session, embedder, post)
    session.commit()
    return MatchResponse(**result)


@router.get("/{post_id}/images/{image_id}/inspect", response_model=InspectResponse)
def inspect_pair(
    post_id: int,
    image_id: int,
    session: Session = Depends(get_session),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
) -> InspectResponse:
    """Explain why a *specific* image is selected or refused for a post —
    force any candidate (e.g. the wolf) and see the guard's verdict."""
    post = _get_post(session, post_id)
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")

    out = decision.inspect_pair(session, embedder, post, image)
    session.commit()
    verdict = out["verdict"]
    return InspectResponse(
        post_id=post.id,
        image_id=image.id,
        similarity=out["similarity"],
        guard={"decision": verdict.decision, "reasons": verdict.reasons},
        image=ImageOut(
            id=image.id, filename=image.filename, subject=image.subject,
            category=image.category, caption=image.caption, attributes=image.attributes,
            confidence=image.confidence, status=image.status,
            flagged_low_confidence=image.flagged_low_confidence,
        ),
    )
