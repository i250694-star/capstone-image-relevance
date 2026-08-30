"""Cost tracking + budget guard. Every AI call is written here so total spend
is auditable and a runaway batch trips the budget before it drains a tier."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import CostEvent
from app.providers.base import Usage


class BudgetExceeded(RuntimeError):
    pass


def record_usage(
    session: Session, usage: Usage, *, job_id: int | None = None, image_id: int | None = None
) -> CostEvent:
    event = CostEvent(
        job_id=job_id,
        provider=usage.provider,
        model=usage.model,
        operation=usage.operation,
        image_id=image_id,
        input_units=usage.input_units,
        output_units=usage.output_units,
        cost_usd=usage.cost_usd,
    )
    session.add(event)
    session.flush()
    return event


def total_cost(session: Session) -> float:
    return float(session.scalar(select(func.coalesce(func.sum(CostEvent.cost_usd), 0.0))) or 0.0)


def enforce_budget(session: Session) -> None:
    """Raise if cumulative estimated cost has exceeded the configured budget."""
    settings = get_settings()
    spent = total_cost(session)
    if spent > settings.cost_budget_usd:
        raise BudgetExceeded(
            f"estimated spend ${spent:.4f} exceeds budget ${settings.cost_budget_usd:.2f}"
        )


def summary(session: Session) -> dict:
    settings = get_settings()
    rows = session.execute(
        select(CostEvent.operation, func.sum(CostEvent.cost_usd), func.count())
        .group_by(CostEvent.operation)
    ).all()
    by_op = {op: round(float(cost or 0.0), 6) for op, cost, _ in rows}
    count = sum(c for _, _, c in rows)
    total = round(sum(by_op.values()), 6)
    return {
        "total_cost_usd": total,
        "call_count": int(count),
        "by_operation": by_op,
        "budget_usd": settings.cost_budget_usd,
        "within_budget": total <= settings.cost_budget_usd,
    }
