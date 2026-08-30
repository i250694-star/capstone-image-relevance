"""End-to-end matching + guard accuracy on a tiny corpus, using the real local
embedder. Proves: fox post picks the fox, the wolf is refused, and a post with
no suitable image returns 'no confident match'."""
from app.db.models import Image, Post
from app.services import decision, matching


def _add_image(session, embedder, filename, subject, category, caption, confidence=0.92):
    img = Image(
        filename=filename, subject=subject, category=category, caption=caption,
        confidence=confidence, status="tagged", flagged_low_confidence=False,
    )
    session.add(img)
    session.flush()
    matching.upsert_embedding(session, embedder, "image", img.id, caption)
    return img


def _add_post(session, embedder, slug, title, body, exp_cat, exp_subj):
    post = Post(slug=slug, title=title, body=body,
                expected_category=exp_cat, expected_subject=exp_subj)
    session.add(post)
    session.flush()
    matching.upsert_embedding(session, embedder, "post", post.id, f"{title}. {body}")
    return post


def _seed(session, embedder):
    fox = _add_image(session, embedder, "fox.jpg", "red fox", "animal",
                     "A red fox standing alert in a forest clearing.")
    wolf = _add_image(session, embedder, "wolf.jpg", "gray wolf", "animal",
                      "A gray wolf walking through a snowy forest.")
    _add_image(session, embedder, "dog.jpg", "domestic dog", "animal",
               "A golden retriever dog sitting in a park.")
    session.commit()
    return fox, wolf


def test_fox_post_selects_fox(session, embedder):
    fox, _ = _seed(session, embedder)
    post = _add_post(session, embedder, "fox-post", "The Behavior of Red Foxes",
                     "Red foxes are cunning wild animals with russet fur that roam forests.",
                     "animal", "red fox")
    session.commit()

    out = decision.decide_for_post(session, embedder, post)
    assert out["no_confident_match"] is False
    assert out["match"]["filename"] == "fox.jpg"
    # Fox must outrank the wolf.
    ranks = {c["filename"]: c["rank"] for c in out["candidates"]}
    assert ranks["fox.jpg"] < ranks["wolf.jpg"]


def test_wolf_refused_for_fox_post(session, embedder):
    _, wolf = _seed(session, embedder)
    post = _add_post(session, embedder, "fox-post2", "The Behavior of Red Foxes",
                     "Red foxes are cunning wild animals with russet fur that roam forests.",
                     "animal", "red fox")
    session.commit()

    out = decision.inspect_pair(session, embedder, post, wolf)
    assert not out["verdict"].accepted
    assert any("subject mismatch" in r.lower() for r in out["verdict"].reasons)


def test_no_confident_match_when_nothing_fits(session, embedder):
    _seed(session, embedder)  # only animals in the corpus
    post = _add_post(session, embedder, "car-post", "Choosing Your First Sports Car",
                     "A guide to fast sports cars, horsepower, and racing stripes on the track.",
                     "vehicle", "sports car")
    session.commit()

    out = decision.decide_for_post(session, embedder, post)
    assert out["no_confident_match"] is True
    assert out["match"] is None
    assert "no confident match" in out["explanation"].lower()
