# EVIDENCE

One pasted proof per requirement (Section 6 of the brief). All output is from a
real run: `alembic upgrade head → scripts.seed → scripts.run_batch →
scripts.run_eval` and live `curl` against the API (default providers: fixture
vision + local fastembed embeddings).

---

## AI processing

### ✅ Vision model produces schema-validated structured output; invalid responses never trusted
`app/schemas/vision.py` (`ImageTags`) validates every response; `app/services/ingestion.py`
raises `InvalidVisionOutput` on failure, which the batch job retries then flags.
Test proof:

```
$ pytest tests/test_vision_schema.py -q
.....                                                                    [100%]
5 passed
```
Covers: unknown category, confidence out of range, missing required field, and
extra/hallucinated field all rejected.

### ✅ Low-confidence classifications are flagged instead of accepted
`cat_01.jpg` has confidence 0.42 (< 0.55 threshold):

```
$ curl -s localhost:8000/images?status=flagged
cat_01.jpg  tabby cat  conf 0.42  status flagged  flagged True
```

### ✅ Images processed through a batch background job with retries
`app/jobs/batch.py` — retries with backoff, per-image failure alert, progress tracking.

```
$ python -m scripts.run_batch
job 1: status=succeeded total=44 processed=44 flagged=1 failed=0 retries=0
```

### ✅ Vision and embedding costs tracked per call
`app/services/cost.py` writes one `cost_events` row per AI call, with a budget guard.

```
$ curl -s localhost:8000/costs
{"total_cost_usd":0.0,"call_count":118,"by_operation":{"embedding":0.0,"vision":0.0},
 "budget_usd":1.0,"within_budget":true}
```
(118 calls: 44 vision + 44 image embeds + 14 post embeds + query-time subject
embeds. $0 on free providers; the Gemini path computes real per-call estimates
via `app/providers/pricing.py`.)

---

## Matching system

### ✅ Image + post embeddings stored; posts return ranked suggestions
```
$ curl -s localhost:8000/posts/1/images   # post 1 = "The Secret Behavior of Red Foxes"
match: fox_01.jpg accepted sim 0.6883
explanation: Selected 'red fox' (fox_01.jpg): similarity 0.688 cleared all guard checks.
top candidates:
  1 fox_01.jpg  red fox      sim 0.6883  accepted
  2 fox_02.jpg  red fox      sim 0.6801  accepted
  3 wolf_01.jpg gray wolf    sim 0.569   rejected
  4 dog_01.jpg  domestic dog sim 0.545   rejected
```

### ✅ Semantic matching works for equivalent concepts
Ranking is cosine over embeddings (`app/services/matching.py`), not keywords.
Measured: post "behavior of red foxes" ↔ caption "a red fox standing in a
forest" = **0.75**; subject "red fox" ↔ "Vulpes vulpes"-style phrasing lands
close while "gray wolf" (0.581) and "domestic dog" (0.572) stay far.

---

## Safety layer

### ✅ The mismatch guard rejects incorrect recommendations — the wolf provably fails
```
$ curl -s localhost:8000/posts/1/images/3/inspect   # force the WOLF onto the fox post
similarity: 0.569
decision: rejected
 reason: Similarity 0.569 below threshold 0.62: subjects don't match closely enough.
 reason: Animal subject mismatch: expected 'red fox', detected 'gray wolf'
         (subject similarity 0.581 < 0.60).
```

### ✅ Rejections include a human-readable explanation
See the two `reason:` lines above, and the `explanation` field on every match response.

### ✅ When no image clears the bar, the system answers "no confident match" with reasons
```
$ curl -s localhost:8000/posts/14/images   # "emperor-penguins" — no penguin image exists
no_confident_match: True
explanation: No confident match. Best candidate 'domestic dog' (dog_01.jpg) was rejected:
  Similarity 0.481 below threshold 0.62: subjects don't match closely enough.
  Animal subject mismatch: expected 'emperor penguin', detected 'domestic dog'
  (subject similarity 0.557 < 0.60).
```

---

## Backend

### ✅ Database models with required indexes
`app/db/models.py`: images, tags, embeddings, posts, suggestions, reviews, jobs,
cost_events. Indexes on `images.category`, `images.status`, `images.filename`,
`tags.image_id`, `tags.value`, `embeddings(owner_type, owner_id)`,
`suggestions(post_id, rank)`, `cost_events.job_id`. Managed via Alembic:

```
$ alembic upgrade head
INFO  [alembic.runtime.migration] Running upgrade  -> 1447611b29b3, initial schema
```

### ✅ API endpoints validated; review workflow (approve/reject/inspect) exists
```
$ curl -s -X POST localhost:8000/posts/1/reviews -H 'Content-Type: application/json' \
       -d '{"image_id":1,"action":"approve","reviewer":"editor","note":"correct fox match"}'
{"id":1,"post_id":1,"image_id":1,"action":"approve","reviewer":"editor",
 "note":"correct fox match","created_at":"2026-08-30T09:37:50+00:00"}

$ curl -s -o /dev/null -w "%{http_code}" -X POST localhost:8000/posts/1/reviews \
       -H 'Content-Type: application/json' -d '{"image_id":1,"action":"maybe"}'
422        # bad input → clean 4xx, never a 500

$ curl -s -o /dev/null -w "%{http_code}" localhost:8000/posts/9999/images
404
```
Inspect endpoint proof: see the guard section above.

---

## Quality & documentation

### ✅ Labeled eval set measures top-1 precision
```
$ python -m scripts.run_eval
Top-1 precision: 1.0 (13/13)
  OK  red-fox-behavior: expected=fox_01.jpg predicted=fox_01.jpg
  OK  gray-wolf-packs: expected=wolf_01.jpg predicted=wolf_01.jpg
  ... (13/13 correct)
```

### ✅ README with architecture explanation + diagram; required files present
`README.md` (architecture + ASCII diagram + run/seed/test steps + limitations),
`capstone.yaml`, `EVIDENCE.md`, `BUILDLOG.md`, `.env.example`, `LICENSE` all present.

---

## Full test suite

```
$ pytest -q
.............                                                            [100%]
13 passed
```
