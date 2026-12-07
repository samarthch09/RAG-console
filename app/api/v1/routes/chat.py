"""Ask questions over one workspace's documents.

Every retrieval is filtered to the workspace in the path, in both Qdrant and
Postgres, and the caller must be a member of the workspace's organization.
Any member (viewer and up) can ask."""
from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.api.v1.deps import get_org_membership
from app.api.v1.providers import get_pipeline
from app.core.config import get_settings
from app.core.responses import ok
from app.db.session import get_db
from app.models import Membership
from app.rag.pipeline import RagPipeline
from app.services.eval_service import get_workspace

log = logging.getLogger(__name__)
router = APIRouter(prefix="/organizations/{org_id}/workspaces/{workspace_id}/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")


def _args(body: ChatRequest, workspace_id: uuid.UUID) -> dict:
    return {"top_k": body.top_k, "mode": body.mode, "filters": {"workspace_id": str(workspace_id)},
            "candidate_k": max(body.top_k, get_settings().rerank_candidate_k)}


@router.post("")
async def chat(org_id: uuid.UUID, workspace_id: uuid.UUID, body: ChatRequest,
               _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db),
               pipeline: RagPipeline = Depends(get_pipeline)):
    await get_workspace(db, org_id, workspace_id)
    # Retrieval, reranking and generation block (network I/O, CPU inference): keep them
    # off the event loop. StreamingResponse iterates the sync generator in a threadpool.
    result = await run_in_threadpool(pipeline.answer, body.question, **_args(body, workspace_id))
    return ok(result.model_dump())


@router.post("/stream")
async def chat_stream(org_id: uuid.UUID, workspace_id: uuid.UUID, body: ChatRequest,
                      _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db),
                      pipeline: RagPipeline = Depends(get_pipeline)):
    await get_workspace(db, org_id, workspace_id)
    args = _args(body, workspace_id)

    def _events():
        try:
            for ev in pipeline.stream(body.question, **args):
                yield f"event: {ev['type']}\ndata: {json.dumps(ev['data'])}\n\n"
        except Exception:   # headers are already sent: report the failure in-band
            log.exception("chat stream failed")
            yield f"event: error\ndata: {json.dumps({'message': 'The answer could not be generated.'})}\n\n"

    return StreamingResponse(_events(), media_type="text/event-stream")
