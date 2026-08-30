"""Batch job control + cost reporting endpoints."""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_session
from app.db.models import Job
from app.jobs.batch import create_job, run_vision_ingest
from app.schemas.api import CostSummary, JobOut
from app.services import cost

router = APIRouter(tags=["jobs"])


def _job_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id, kind=job.kind, status=job.status, total=job.total,
        processed=job.processed, failed=job.failed, flagged=job.flagged,
        retries=job.retries, error=job.error,
    )


@router.post("/jobs/vision-ingest", response_model=JobOut, status_code=202)
def start_vision_ingest(
    background: BackgroundTasks,
    force: bool = False,
    session: Session = Depends(get_session),
) -> JobOut:
    """Kick off the vision batch job off the request path."""
    job = create_job(session, "vision_ingest")
    background.add_task(run_vision_ingest, job.id, force)
    return _job_out(job)


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, session: Session = Depends(get_session)) -> JobOut:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return _job_out(job)


@router.get("/costs", response_model=CostSummary)
def cost_report(session: Session = Depends(get_session)) -> CostSummary:
    """Per-operation cost totals with a budget check."""
    return CostSummary(**cost.summary(session))
