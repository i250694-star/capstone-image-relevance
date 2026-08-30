"""Seed demo data: register the image corpus (as pending, to be tagged by the
batch job) and load blog posts (embedding their text into the vector space).
Idempotent — safe to re-run. Run: `python -m scripts.seed`."""
from __future__ import annotations

import json
import os

from app.core.config import get_settings
from app.db.database import SessionLocal
from app.db.models import Image, Post
from app.providers.embeddings import build_embedding_provider
from app.services import matching
from app.services.ingestion import get_or_create_image

CORPUS_PATH = "data/corpus.json"
POSTS_PATH = "data/posts.json"


def seed_images(session) -> int:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)
    for entry in corpus:
        img = get_or_create_image(session, entry["filename"], entry.get("query"))
        # Keep the intended category as a hint only if not yet tagged.
        if img.category is None:
            img.category = None  # left for the vision job to fill
    session.commit()
    return len(corpus)


def seed_posts(session, embedder) -> int:
    with open(POSTS_PATH, encoding="utf-8") as f:
        posts = json.load(f)
    for entry in posts:
        post = session.query(Post).filter_by(slug=entry["slug"]).one_or_none()
        if post is None:
            post = Post(slug=entry["slug"])
            session.add(post)
        post.title = entry["title"]
        post.body = entry["body"]
        post.expected_category = entry.get("expected_category")
        post.expected_subject = entry.get("expected_subject")
        session.flush()
        # Embed title + body into the shared vector space.
        matching.upsert_embedding(
            session, embedder, "post", post.id, f"{post.title}. {post.body}"
        )
    session.commit()
    return len(posts)


def main() -> None:
    if not os.path.exists(CORPUS_PATH):
        raise SystemExit(f"missing {CORPUS_PATH} — run scripts/build_seed_data or fetch data first")
    session = SessionLocal()
    try:
        embedder = build_embedding_provider(get_settings())
        n_images = seed_images(session)
        n_posts = seed_posts(session, embedder)
        print(f"seeded {n_images} images (pending) and {n_posts} posts (embedded)")
    finally:
        session.close()


if __name__ == "__main__":
    main()
