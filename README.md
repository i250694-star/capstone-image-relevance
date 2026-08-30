# AI Image Understanding & Content Matching Engine

Understands an image library with a vision model, tags it, embeds captions and
blog-post text into one semantic space, and matches the **right** image to the
**right** post — a red-fox post gets the red-fox photo, never the wolf. When no
image is good enough, it refuses with an explanation instead of guessing.

The production-critical part is the **mismatch guard**: a safety layer that
combines semantic similarity, classification confidence, and a subject/category
cross-check to answer *"is this recommendation actually good enough?"* — and
says no, with reasons, when it isn't.

> Track: Backend AI Engineering · Stack: Python + FastAPI · $0 (Gemini Flash free
> tier / local Ollama / offline fixtures) · one dedicated public repo.

---

## What it does (the five parts)

1. **Image ingestion & classification** — every image runs through a vision
   model that returns **schema-validated** structured metadata
   (`subject`, `category`, `attributes`, `caption`, `confidence`). Invalid
   responses are retried then flagged — never trusted. Low-confidence
   classifications are flagged for review.
2. **Semantic matching** — caption + post text are embedded into one vector
   space; images are ranked per post by cosine similarity. Concepts match, not
   words ("red fox" ≈ "Vulpes vulpes").
3. **The mismatch guard** — the decision core (`app/services/guard.py`).
4. **Background processing** — vision + embedding run as a batch job with
   retries, progress, and per-call cost tracking, off the request path.
5. **Review API** — approve / reject a pairing and inspect *why* an image was
   selected or refused.

## Architecture

```
 Images ──(batch job: vision model)──▶ {subject, tags, caption, confidence}
                                             │  validate vs schema (retry/flag)
                                             ▼
                                        image_metadata ──embed(caption)──▶ image_vectors
 Posts ─────────────────── embed(title + body) ──────────────────────────▶ post_vectors
                                             │
   GET /posts/{id}/images                    ▼
        ┌───────────────────────────────────────────────────────────┐
        │  Similarity ranking  (cosine: image_vectors · post_vector) │
        │                         │                                   │
        │                         ▼                                   │
        │  Mismatch guard  =  similarity ≥ τ_sim                      │
        │                  AND confidence ≥ τ_conf                    │
        │                  AND category matches                      │
        │                  AND subject_similarity ≥ τ_subj  ◀── fox/wolf tripwire
        └───────────────────────────────────────────────────────────┘
                     │ accepted → ranked, explained match
                     │ nothing clears → "no confident match" + reasons
                     ▼
             Review API: approve / reject / inspect
```

Layered: **data** (`app/db`), **logic** (`app/services`, `app/jobs`,
`app/providers`), **HTTP** (`app/api`). The guard is pure and unit-tested in
isolation.

## Run it (a stranger can, on a clean machine)

```bash
docker compose up
```

That brings up Postgres, applies migrations, seeds the demo corpus + posts, and
serves the API on `http://localhost:8000`. Then tag the corpus and try the demo:

```bash
# 1. Run the vision batch job over the corpus (fixture provider by default — no key)
curl -X POST localhost:8000/jobs/vision-ingest

# 2. The fox post ranks the fox first; wolf and dog rank lower and are refused
curl localhost:8000/posts/1/images

# 3. Force the wolf as a candidate for the fox post → guard rejects it, with reason
curl localhost:8000/posts/1/images/3/inspect

# 4. A post with no suitable image → "no confident match" + reasons
curl localhost:8000/posts/14/images

# 5. Cost log — every AI call attributed
curl localhost:8000/costs
```

Interactive API docs at `http://localhost:8000/docs`.

### Local (no Docker)

```bash
python -m venv .venv && . .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # defaults: sqlite-free Postgres URL, fixture + local providers
alembic upgrade head
python -m scripts.seed
python -m scripts.run_batch     # tag the corpus (batch job)
python -m scripts.run_eval      # top-1 precision
uvicorn app.main:app --reload
```

Set `DATABASE_URL=sqlite:///./dev.db` in `.env` to run without Postgres.

## The $0 model stack (swap providers via env, no code change)

| Role      | Default (offline, reproducible) | Best results (free tier)      | Local alternative        |
|-----------|---------------------------------|-------------------------------|--------------------------|
| Vision    | `fixture` (replays committed tags) | `gemini` (Gemini Flash, free key) | `ollama` (llava/moondream) |
| Embeddings| `local` (fastembed / ONNX, 384-d) | `gemini` (text-embedding-004) | fastembed (same)         |

The default path needs **no API key and no network** at request time, so the
matching/guard/eval demo reproduces exactly. To run real vision over real
images: get a free key at [AI Studio](https://aistudio.google.com/apikey),
`PEXELS_API_KEY=… python -m scripts.download_corpus`, then set
`VISION_PROVIDER=gemini` and re-run the batch job.

## The mismatch guard & threshold tuning

Three independent signals, each of which can veto (`app/services/guard.py`):

| Signal | Threshold (env) | Why |
|--------|-----------------|-----|
| Caption similarity | `GUARD_SIMILARITY_THRESHOLD=0.62` | Is the image about the same thing as the post? |
| Classification confidence | `GUARD_LOW_CONFIDENCE_THRESHOLD=0.55` | Don't trust a shaky vision result. |
| Category match | (exact) | An animal post shouldn't get a vehicle. |
| Subject similarity | `GUARD_SUBJECT_THRESHOLD=0.60` | **The fox/wolf tripwire** — right category, wrong species. |

**Tuned on the labeled eval set.** Measured cosine values (fastembed
`bge-small-en-v1.5`) for the fox post:

- caption similarity: fox_01 **0.688**, fox_02 0.680, gray wolf **0.569**, dog 0.545
- subject similarity: fox↔fox **1.00**, fox↔wolf **0.581**, fox↔dog 0.572

Both signals separate fox from wolf, so `0.62` (similarity) and `0.60` (subject)
sit cleanly in the gaps. The wolf on a fox post is rejected on **both** counts.

## Quality: top-1 precision

Labeled eval set: **13 posts**, each with one correct image
(`data/eval_labels.json`). `python -m scripts.run_eval`:

**Top-1 precision = 1.0 (13/13).**

Honest caveat: the corpus (44 images, 6 categories) and eval set are small and
curated, so a perfect score reflects clean, well-separated categories — not a
claim about arbitrary web images. The guard's *value* is shown by the wolf
rejection and the no-match refusal, not just the precision number.

## API surface

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/jobs/vision-ingest?force=` | Start the vision batch job (background) |
| GET  | `/jobs/{id}` | Job progress (total/processed/flagged/failed/retries) |
| GET  | `/posts/{id}/images` | Ranked, guarded suggestions (or "no confident match") |
| GET  | `/posts/{id}/images/{image_id}/inspect` | Why one image is selected/refused |
| GET  | `/images?status=` | List images / filter flagged |
| POST | `/posts/{id}/reviews` | Approve / reject a pairing (human-in-the-loop) |
| GET  | `/posts/{id}/reviews` | Review history |
| GET  | `/costs` | Per-operation cost totals + budget check |

## Tests

```bash
pytest
```

Covers schema validation (rejects bad model output), the mismatch guard (every
veto path), and end-to-end matching accuracy (fox selected, wolf refused,
no-match refused) using the real local embedder.

## Limitations

- Similarity is computed in-process with numpy (fine at ~50 images; swap in
  pgvector for scale — the DB image is already `pgvector/pgvector`).
- The `expected_subject` guard cross-check relies on editorial metadata on the
  post; without it the guard still applies similarity + confidence + category.
- The fixture vision provider is for reproducible demos/eval; real-world
  accuracy depends on the live vision model you plug in.
- Batch jobs run in-process (FastAPI BackgroundTasks); a multi-worker
  deployment would want a real queue.

See `EVIDENCE.md` for one pasted proof per requirement, and `BUILDLOG.md` for the
AI-assisted build log.

## License

MIT — see `LICENSE`.
