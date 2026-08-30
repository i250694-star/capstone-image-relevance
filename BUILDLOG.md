# BUILDLOG

An honest log of how this was built, where AI assistance helped, where it was
wrong, and what I changed. (Per the ground rules: I can explain any 2–3 lines of
this codebase.)

## Design decisions

- **Provider abstraction (vision + embeddings).** Chose to put vision and
  embeddings behind small interfaces (`app/providers/`) with three vision
  backends (Gemini / Ollama / fixture) and two embedding backends
  (local fastembed / Gemini). Reason: the brief asks for a $0, reproducible
  demo, but "best results" wants Gemini Flash. The abstraction lets the default
  path run offline and deterministically (so the eval and fox/wolf demo
  reproduce with no key), while a single env var switches to the live model.
- **Guard as a pure function.** `app/services/guard.py` takes pre-computed
  features and returns a verdict with no I/O, so it is unit-testable and its
  thresholds are tunable in isolation — it's the decision core, built first.
- **In-process cosine, not pgvector.** At ~50 images, numpy cosine is simpler
  and exact. The DB image is still `pgvector/pgvector` so scaling up is a small
  change, not a rewrite.
- **Two independent guard signals for fox/wolf.** Caption similarity alone put
  the wolf (0.569) just under the fox (0.688) — too fragile. Adding the subject
  cross-check (fox↔wolf = 0.581 vs fox↔fox = 1.0) makes the rejection robust:
  the wolf fails on *both* similarity and subject.

## Where AI assistance helped

- Scaffolding the FastAPI + SQLAlchemy layered structure and the Alembic setup
  quickly.
- Drafting the ~44-image fixture corpus, posts, and eval labels with consistent
  filenames across four JSON files.
- Boilerplate for the provider classes and the batch-job retry loop.

## Where AI was wrong / what I changed

- **Missing `expected_subject` column.** The decision/guard code referenced
  `post.expected_subject`, but the first `Post` model only had
  `expected_category`. Caught it before running; added the column and
  regenerated the migration.
- **Optional vs required schema fields.** An early "missing required field" test
  omitted `attributes` — but `attributes` has a default, so it's optional and the
  test wrongly expected a failure. Changed the test to omit `confidence` (truly
  required).
- **Test DB bleed.** The in-memory SQLite engine fixture was session-scoped, so
  committed rows from one matching test collided (UNIQUE on `images.filename`)
  with the next. Made the engine fixture function-scoped for isolation.
- **Similarity threshold was nearly too tight.** Initial instinct was a single
  similarity cut-off; measurements showed fox 0.688 vs wolf 0.569 — a real but
  narrow gap. Rather than overfit that number, I leaned on the subject
  cross-check as the primary fox/wolf defense and kept similarity as a second
  gate.

## Environment notes

- The build machine intercepts TLS, so pip and HuggingFace downloads failed cert
  verification. Fixed by trusting the system cert store (`pip-system-certs`) and
  pip trusted-hosts — no verification disabled in the app itself.
- Verified locally against SQLite (`DATABASE_URL=sqlite:///./dev.db`); the
  committed path for evaluators is Postgres via `docker compose up`. The same
  Alembic migration runs on both (batch/`render_as_batch` mode).

## What I'd do next (stretch)

- Auto alt-text from the caption (already have it — expose an endpoint).
- Near-duplicate detection via embedding distance.
- Swap in pgvector and push the corpus past a few hundred images.
