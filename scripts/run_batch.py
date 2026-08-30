"""Run the vision batch job from the CLI (no HTTP needed).
Usage: `python -m scripts.run_batch [--force]`."""
from __future__ import annotations

import sys

from app.db.database import SessionLocal
from app.jobs.batch import create_job, run_vision_ingest


def main() -> None:
    force = "--force" in sys.argv
    session = SessionLocal()
    try:
        job = create_job(session, "vision_ingest")
        job_id = job.id
    finally:
        session.close()

    run_vision_ingest(job_id, force=force)

    session = SessionLocal()
    try:
        from app.db.models import Job

        job = session.get(Job, job_id)
        print(
            f"job {job.id}: status={job.status} total={job.total} "
            f"processed={job.processed} flagged={job.flagged} "
            f"failed={job.failed} retries={job.retries}"
        )
    finally:
        session.close()


if __name__ == "__main__":
    main()
