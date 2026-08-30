"""Background batch job: run the vision model over the image corpus with
retries, progress tracking, per-call cost logging, and a budget guard. Slow,
bulk AI work runs here — never on the request path."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from sqlalchemy import select

from app.core.config import get_settings
from app.db.database import SessionLocal
from app.db.models import Image, Job
from app.providers.embeddings import build_embedding_provider
from app.providers.vision import build_vision_provider
from app.services import cost, matching
from app.services.ingestion import InvalidVisionOutput, apply_tags, validate_vision

log = logging.getLogger("batch")

IMAGE_DIR = "data/images"


def create_job(session, kind: str = "vision_ingest") -> Job:
    job = Job(kind=kind, status="queued")
    session.add(job)
    session.commit()
    return job


def _process_one(session, vision, embedder, image: Image, job: Job) -> str:
    """Tag + embed a single image, with retry/backoff. Returns terminal status."""
    settings = get_settings()
    image_path = f"{IMAGE_DIR}/{image.filename}"
    last_error: Exception | None = None

    for attempt in range(1, settings.batch_max_retries + 1):
        try:
            cost.enforce_budget(session)  # budget guard before every paid call
            result = vision.classify(image_path, image.filename)
            cost.record_usage(session, result.usage, job_id=job.id, image_id=image.id)
            tags = validate_vision(result)          # rejects invalid model output
            apply_tags(session, image, tags)
            # Embed the caption into the shared vector space.
            matching.upsert_embedding(
                session, embedder, "image", image.id, tags.caption, job_id=job.id
            )
            session.commit()
            return image.status  # "tagged" or "flagged"
        except InvalidVisionOutput as exc:
            last_error = exc
            log.warning("image %s invalid vision output (attempt %d): %s",
                        image.filename, attempt, exc)
        except Exception as exc:  # transient provider/network error
            last_error = exc
            log.warning("image %s vision call failed (attempt %d): %s",
                        image.filename, attempt, exc)
        job.retries += 1
        session.commit()
        time.sleep(settings.batch_retry_base_delay * attempt)  # linear backoff

    # Exhausted retries — flag as failed (failure alert), never silently accept.
    session.rollback()
    image.status = "failed"
    session.commit()
    log.error("ALERT image %s permanently failed after %d attempts: %s",
              image.filename, settings.batch_max_retries, last_error)
    return "failed"


def run_vision_ingest(job_id: int, force: bool = False) -> None:
    """Entry point run in the background. Idempotent: already-tagged images are
    skipped unless force=True, so a retried job re-does only unfinished work."""
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        vision = build_vision_provider(get_settings())
        embedder = build_embedding_provider(get_settings())

        pending_status = ("pending", "failed") if not force else (
            "pending", "failed", "tagged", "flagged"
        )
        images = list(
            session.scalars(select(Image).where(Image.status.in_(pending_status)).order_by(Image.id))
        )
        job.status = "running"
        job.total = len(images)
        job.processed = job.failed = job.flagged = 0
        job.started_at = datetime.now(timezone.utc)
        session.commit()

        for image in images:
            status = _process_one(session, vision, embedder, image, job)
            job.processed += 1
            if status == "failed":
                job.failed += 1
            elif status == "flagged":
                job.flagged += 1
            session.commit()  # progress visible mid-run

        job.status = "succeeded" if job.failed == 0 else "completed_with_failures"
        job.finished_at = datetime.now(timezone.utc)
        session.commit()
        log.info("job %d done: %d processed, %d flagged, %d failed",
                 job.id, job.processed, job.flagged, job.failed)
    except Exception as exc:
        session.rollback()
        job = session.get(Job, job_id)
        if job:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = datetime.now(timezone.utc)
            session.commit()
        log.exception("job %d crashed", job_id)
        raise
    finally:
        session.close()
