from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.v1.deps import get_current_user
from app.api.v1.providers import get_pipeline
from app.core.config import get_settings
from app.core.responses import ok
from app.models import User
from app.rag.pipeline import RagPipeline

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")


@router.post("")
async def chat(body: ChatRequest, _user: User = Depends(get_current_user),
               pipeline: RagPipeline = Depends(get_pipeline)):
    # Retrieval, reranking and generation block (network I/O, CPU inference): keep
    # them off the event loop. The SSE route iterates its sync generator in a threadpool already.
    result = await run_in_threadpool(pipeline.answer, body.question, top_k=body.top_k, mode=body.mode,
                                     candidate_k=max(body.top_k, get_settings().rerank_candidate_k))
    return ok(result.model_dump())


@router.post("/stream")
async def chat_stream(body: ChatRequest, _user: User = Depends(get_current_user),
                      pipeline: RagPipeline = Depends(get_pipeline)):
    def _events():
        candidate_k = max(body.top_k, get_settings().rerank_candidate_k)
        for ev in pipeline.stream(body.question, top_k=body.top_k, mode=body.mode, candidate_k=candidate_k):
            yield f"event: {ev['type']}\ndata: {json.dumps(ev['data'])}\n\n"

    return StreamingResponse(_events(), media_type="text/event-stream")
