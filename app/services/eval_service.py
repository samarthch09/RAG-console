"""Evaluation datasets and runs, scoped to a workspace inside an organization."""
from __future__ import annotations

import datetime as _dt
import logging
import uuid
from dataclasses import asdict

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import ConflictError, NotFoundError
from app.evaluation.dataset import EvalCase
from app.evaluation.runner import EvalConfig, run_eval
from app.models import EvaluationDataset, EvaluationItem, EvaluationResult, EvaluationRun, Workspace
from app.models.enums import EvalRunStatus
from app.rag.pipeline import RagPipeline

log = logging.getLogger(__name__)

# A run still RUNNING after this long died without recording an outcome (process
# killed, request dropped). Runs are synchronous today, so this is generous.
STALE_AFTER = _dt.timedelta(minutes=30)


async def get_workspace(db: AsyncSession, org_id: uuid.UUID, workspace_id: uuid.UUID) -> Workspace:
    ws = await db.get(Workspace, workspace_id)
    if ws is None or ws.organization_id != org_id:
        raise NotFoundError("Workspace not found.")
    return ws


async def create_dataset(db: AsyncSession, workspace_id: uuid.UUID, *, name: str, description: str | None,
                         items: list[dict], user_id: uuid.UUID) -> tuple[EvaluationDataset, int]:
    ds = EvaluationDataset(workspace_id=workspace_id, name=name, description=description, created_by=user_id)
    db.add(ds)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(f"A dataset named '{name}' already exists in this workspace.") from exc
    for position, it in enumerate(items):
        db.add(EvaluationItem(dataset_id=ds.id, position=position, external_id=it.get("id"),
                              question=it["question"],
                              expected_answer=it.get("expected_answer"),
                              relevant_chunk_ids=list(it["relevant_ids"]),
                              question_type=it.get("type") or "general"))
    await db.commit()
    return ds, len(items)


async def list_datasets(db: AsyncSession, workspace_id: uuid.UUID) -> list[tuple[EvaluationDataset, int]]:
    counts = (select(EvaluationItem.dataset_id, func.count().label("n"))
              .group_by(EvaluationItem.dataset_id).subquery())
    res = await db.execute(
        select(EvaluationDataset, func.coalesce(counts.c.n, 0))
        .outerjoin(counts, counts.c.dataset_id == EvaluationDataset.id)
        .where(EvaluationDataset.workspace_id == workspace_id)
        .order_by(EvaluationDataset.created_at.desc())
    )
    return [(ds, n) for ds, n in res.all()]


async def get_dataset(db: AsyncSession, workspace_id: uuid.UUID, dataset_id: uuid.UUID) -> EvaluationDataset:
    ds = await db.get(EvaluationDataset, dataset_id)
    if ds is None or ds.workspace_id != workspace_id:
        raise NotFoundError("Evaluation dataset not found.")
    return ds


async def run_dataset(db: AsyncSession, ds: EvaluationDataset, pipeline: RagPipeline, cfg: EvalConfig,
                      user_id: uuid.UUID) -> EvaluationRun:
    """Run synchronously and persist the summary plus one row per question.

    A failure is recorded on the run (status=failed, error) instead of being lost."""
    items = list((await db.execute(
        select(EvaluationItem).where(EvaluationItem.dataset_id == ds.id).order_by(EvaluationItem.position)
    )).scalars().all())
    run = EvaluationRun(dataset_id=ds.id, status=EvalRunStatus.RUNNING, config=asdict(cfg), created_by=user_id)
    db.add(run)
    await db.commit()

    run_id = run.id
    cases = [EvalCase(id=str(i.id), question=i.question, relevant_ids=set(i.relevant_chunk_ids or []),
                      expected_answer=i.expected_answer, type=i.question_type) for i in items]
    try:
        # Pipeline calls are blocking (embedding / LLM I/O): keep them off the event loop.
        report = await run_in_threadpool(run_eval, pipeline, cases, cfg)
    except Exception as exc:  # noqa: BLE001 - recorded on the run, then surfaced via status
        return await _mark_failed(db, run_id, exc)

    try:
        for row in report.items:
            scores = {k: v for k, v in row.items()
                      if k not in ("case_id", "type", "retrieved_ids", "answer", "latency_ms")}
            db.add(EvaluationResult(run_id=run_id, item_id=uuid.UUID(row["case_id"]),
                                    retrieved_ids=row["retrieved_ids"], scores=scores,
                                    answer=row.get("answer"), latency_ms=row["latency_ms"]))
        run.status, run.metrics, run.metrics_by_type = EvalRunStatus.COMPLETED, report.summary, report.by_type
        run.completed_at = _dt.datetime.now(_dt.timezone.utc)
        await db.commit()
    except Exception as exc:  # noqa: BLE001 - persisting results failed; the run must not stay RUNNING
        return await _mark_failed(db, run_id, exc)
    return run


async def _mark_failed(db: AsyncSession, run_id: uuid.UUID, exc: Exception) -> EvaluationRun:
    """Record a failure in a fresh transaction (the current one may be broken)."""
    log.exception("evaluation run failed", extra={"run_id": str(run_id)})
    await db.rollback()
    await db.execute(update(EvaluationRun).where(EvaluationRun.id == run_id).values(
        status=EvalRunStatus.FAILED, error=f"{type(exc).__name__}: {exc}",
        completed_at=_dt.datetime.now(_dt.timezone.utc)))
    await db.commit()
    return await db.get(EvaluationRun, run_id, populate_existing=True)


async def _expire_stale(db: AsyncSession, runs: list[EvaluationRun]) -> None:
    """Mark RUNNING runs older than STALE_AFTER as failed so they don't show as running forever."""
    now = _dt.datetime.now(_dt.timezone.utc)
    stale = []
    for run in runs:
        created = run.created_at
        if created is not None and created.tzinfo is None:  # SQLite returns naive UTC
            created = created.replace(tzinfo=_dt.timezone.utc)
        if run.status == EvalRunStatus.RUNNING and created is not None and now - created > STALE_AFTER:
            run.status, run.completed_at = EvalRunStatus.FAILED, now
            run.error = "Run did not finish (no outcome recorded within the time limit)."
            stale.append(run)
    if stale:
        await db.commit()


async def list_runs(db: AsyncSession, dataset_id: uuid.UUID) -> list[EvaluationRun]:
    res = await db.execute(select(EvaluationRun).where(EvaluationRun.dataset_id == dataset_id)
                           .order_by(EvaluationRun.created_at.desc()))
    runs = list(res.scalars().all())
    await _expire_stale(db, runs)
    return runs


async def get_run(db: AsyncSession, dataset_id: uuid.UUID, run_id: uuid.UUID) -> EvaluationRun:
    run = await db.get(EvaluationRun, run_id)
    if run is None or run.dataset_id != dataset_id:
        raise NotFoundError("Evaluation run not found.")
    await _expire_stale(db, [run])
    return run


async def get_run_results(db: AsyncSession, run_id: uuid.UUID) -> list[tuple[EvaluationResult, EvaluationItem]]:
    res = await db.execute(select(EvaluationResult, EvaluationItem)
                           .join(EvaluationItem, EvaluationItem.id == EvaluationResult.item_id)
                           .where(EvaluationResult.run_id == run_id).order_by(EvaluationItem.position))
    return [(r, i) for r, i in res.all()]
