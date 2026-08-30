"""FastAPI application entrypoint. Wires the HTTP layer to the services;
keeps data / logic / HTTP separated."""
from __future__ import annotations

import logging

from fastapi import FastAPI

from app.api import jobs, posts, review

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(
    title="AI Image Understanding & Content Matching Engine",
    description=(
        "Understands an image library, tags it with a vision model, and matches "
        "the right image to the right post — refusing when no image is good enough."
    ),
    version="1.0.0",
)

app.include_router(posts.router)
app.include_router(review.router)
app.include_router(jobs.router)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}
