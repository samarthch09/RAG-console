"""Evaluation datasets and runs for a workspace.

Reads need org membership; creating datasets and starting runs need EDITOR.
Runs execute synchronously for now (datasets are small); moving them onto the
durable job queue is a follow-up."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import get_org_membership, require_role
from app.api.v1.providers import get_pipeline
from app.core.exceptions import ValidationError
from app.core.responses import ok
from app.db.session import get_db
from app.evaluation.runner import EvalConfig
from app.models import EvaluationDataset, EvaluationRun, Membership
from app.models.enums import Role
from app.rag.pipeline import RagPipeline
from app.services import eval_service

router = APIRouter(prefix="/organizations/{org_id}/workspaces/{workspace_id}/evaluations",
                   tags=["evaluations"])


class RefIn(BaseModel):
    """Names a relevant passage by where it is, not by chunk id: the chunk(s) of
    `filename` in this workspace whose text contains `quote` (whitespace-insensitive)."""
    filename: str = Field(min_length=1, max_length=512)
    quote: str = Field(min_length=8, max_length=500)


class ItemIn(BaseModel):
    id: str | None = Field(None, max_length=128)
    question: str = Field(min_length=1, max_length=2000)
    relevant_ids: list[str] = Field(default_factory=list, max_length=50)
    relevant_refs: list[RefIn] = Field(default_factory=list, max_length=20)
    expected_answer: str | None = Field(None, max_length=4000)
    type: str | None = Field(None, max_length=64)

    @model_validator(mode="after")
    def _needs_relevance(self):
        if not self.relevant_ids and not self.relevant_refs:
            raise ValueError("give relevant_ids or relevant_refs")
        return self


class DatasetIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(None, max_length=2000)
    items: list[ItemIn] = Field(min_length=1, max_length=1000)


class RunIn(BaseModel):
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(40, ge=1, le=200)
    rerank: bool = False
    generate: bool = False
    name: str | None = Field(None, max_length=120)

    @field_validator("candidate_k")
    @classmethod
    def _ck(cls, v, info):
        if v < info.data.get("top_k", 1):
            raise ValueError("candidate_k must be >= top_k")
        return v


def _dataset_out(ds: EvaluationDataset, n: int) -> dict:
    return {"id": str(ds.id), "name": ds.name, "description": ds.description, "item_count": n,
            "created_at": ds.created_at.isoformat() if ds.created_at else None}


def _run_out(run: EvaluationRun) -> dict:
    return {"id": str(run.id), "dataset_id": str(run.dataset_id), "status": run.status.value,
            "config": run.config, "metrics": run.metrics, "metrics_by_type": run.metrics_by_type,
            "error": run.error,
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None}


@router.post("/datasets", status_code=201)
async def create_dataset(org_id: uuid.UUID, workspace_id: uuid.UUID, body: DatasetIn,
                         m: Membership = Depends(require_role(Role.EDITOR)),
                         db: AsyncSession = Depends(get_db)):
    await eval_service.get_workspace(db, org_id, workspace_id)
    ext_ids = [i.id for i in body.items if i.id]
    if len(ext_ids) != len(set(ext_ids)):
        raise ValidationError("Item ids must be unique within a dataset.")
    ds, n = await eval_service.create_dataset(db, workspace_id, name=body.name, description=body.description,
                                              items=[i.model_dump() for i in body.items], user_id=m.user_id)
    return ok(_dataset_out(ds, n))


@router.get("/datasets")
async def list_datasets(org_id: uuid.UUID, workspace_id: uuid.UUID,
                        _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db)):
    await eval_service.get_workspace(db, org_id, workspace_id)
    return ok([_dataset_out(ds, n) for ds, n in await eval_service.list_datasets(db, workspace_id)])


@router.post("/datasets/{dataset_id}/runs", status_code=201)
async def start_run(org_id: uuid.UUID, workspace_id: uuid.UUID, dataset_id: uuid.UUID, body: RunIn,
                    m: Membership = Depends(require_role(Role.EDITOR)), db: AsyncSession = Depends(get_db),
                    pipeline: RagPipeline = Depends(get_pipeline)):
    await eval_service.get_workspace(db, org_id, workspace_id)
    ds = await eval_service.get_dataset(db, workspace_id, dataset_id)
    if body.rerank and getattr(pipeline, "reranker", None) is None:
        raise ValidationError("rerank=true requested but no reranker is configured (RERANKER=none).")
    # Tenant scoping: retrieval only sees chunks tagged with this workspace. Chunks
    # without a workspace_id are never returned, so a run fails closed, not open.
    cfg = EvalConfig(name=body.name or f"{body.mode}{' + rerank' if body.rerank else ''}", mode=body.mode,
                     top_k=body.top_k, candidate_k=body.candidate_k, rerank=body.rerank, generate=body.generate,
                     filters={"workspace_id": str(workspace_id)})
    run = await eval_service.run_dataset(db, ds, pipeline, cfg, m.user_id)
    return ok(_run_out(run))


@router.get("/datasets/{dataset_id}/runs")
async def list_runs(org_id: uuid.UUID, workspace_id: uuid.UUID, dataset_id: uuid.UUID,
                    _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db)):
    await eval_service.get_workspace(db, org_id, workspace_id)
    ds = await eval_service.get_dataset(db, workspace_id, dataset_id)
    return ok([_run_out(r) for r in await eval_service.list_runs(db, ds.id)])


@router.get("/datasets/{dataset_id}/runs/{run_id}")
async def get_run(org_id: uuid.UUID, workspace_id: uuid.UUID, dataset_id: uuid.UUID, run_id: uuid.UUID,
                  _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db)):
    await eval_service.get_workspace(db, org_id, workspace_id)
    ds = await eval_service.get_dataset(db, workspace_id, dataset_id)
    run = await eval_service.get_run(db, ds.id, run_id)
    results = await eval_service.get_run_results(db, run.id)
    return ok({**_run_out(run), "results": [
        {"item_id": str(item.id), "external_id": item.external_id, "question": item.question,
         "type": item.question_type, "relevant_ids": item.relevant_chunk_ids,
         "retrieved_ids": res.retrieved_ids, "scores": res.scores, "answer": res.answer,
         "latency_ms": res.latency_ms}
        for res, item in results]})
