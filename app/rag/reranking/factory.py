"""Builds a reranker by name, so the API and the benchmark CLI choose the same way."""
from __future__ import annotations

from app.rag.reranking.base import Reranker

RERANKERS = ("none", "lexical", "cross-encoder")


def build_reranker(name: str, **kwargs) -> Reranker | None:
    if name == "none":
        return None
    if name == "lexical":
        from app.rag.reranking.lexical import LexicalReranker
        return LexicalReranker(**kwargs)
    if name == "cross-encoder":
        # optional dependency: pip install -r requirements/rerank.txt
        from app.integrations.crossencoder.reranker import CrossEncoderReranker
        return CrossEncoderReranker(**kwargs)
    raise ValueError(f"unknown reranker {name!r}; choose from {RERANKERS}")
