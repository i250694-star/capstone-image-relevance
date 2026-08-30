"""Human-in-the-loop review workflow: approve / reject a suggested pairing,
list images, and list recorded reviews."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_session
from app.db.models import Image, Post, Review
from app.schemas.api import ImageOut, ReviewIn, ReviewOut

router = APIRouter(tags=["review"])


@router.get("/images", response_model=list[ImageOut])
def list_images(
    status: str | None = None,
    session: Session = Depends(get_session),
) -> list[ImageOut]:
    stmt = select(Image).order_by(Image.id)
    if status:
        stmt = stmt.where(Image.status == status)
    return [
        ImageOut(
            id=i.id, filename=i.filename, subject=i.subject, category=i.category,
            caption=i.caption, attributes=i.attributes, confidence=i.confidence,
            status=i.status, flagged_low_confidence=i.flagged_low_confidence,
        )
        for i in session.scalars(stmt)
    ]


@router.post("/posts/{post_id}/reviews", response_model=ReviewOut, status_code=201)
def create_review(
    post_id: int,
    payload: ReviewIn,
    session: Session = Depends(get_session),
) -> ReviewOut:
    """Approve or reject a post↔image pairing (human decision on top of the guard)."""
    if session.get(Post, post_id) is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    if session.get(Image, payload.image_id) is None:
        raise HTTPException(status_code=404, detail=f"image {payload.image_id} not found")

    review = Review(
        post_id=post_id, image_id=payload.image_id, action=payload.action,
        reviewer=payload.reviewer, note=payload.note,
    )
    session.add(review)
    session.commit()
    return ReviewOut(
        id=review.id, post_id=review.post_id, image_id=review.image_id,
        action=review.action, reviewer=review.reviewer, note=review.note,
        created_at=review.created_at.isoformat(),
    )


@router.get("/posts/{post_id}/reviews", response_model=list[ReviewOut])
def list_reviews(post_id: int, session: Session = Depends(get_session)) -> list[ReviewOut]:
    reviews = session.scalars(
        select(Review).where(Review.post_id == post_id).order_by(Review.id)
    )
    return [
        ReviewOut(
            id=r.id, post_id=r.post_id, image_id=r.image_id, action=r.action,
            reviewer=r.reviewer, note=r.note, created_at=r.created_at.isoformat(),
        )
        for r in reviews
    ]
