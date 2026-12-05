"""End-to-end RAG pipeline: retrieve -> (rerank) -> generate -> validate citations."""
from __future__ import annotations

import time

from app.rag.generation.citations import validate_citations
from app.rag.generation.generator import LLMAnswerer
from app.rag.generation.schema import AnswerResult, Citation, RetrievalMeta, Usage
from app.rag.reranking.base import Reranker
from app.rag.retrieval.base import HybridRetriever


class RagPipeline:
    def __init__(self, retriever: HybridRetriever, generator: LLMAnswerer, reranker: Reranker | None = None):
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker

    def answer(self, question: str, *, top_k: int = 5, candidate_k: int = 40,
               mode: str = "hybrid", filters: dict | None = None) -> AnswerResult:
        started = time.perf_counter()
        candidates = self.retriever.search(question, top_k=candidate_k, candidate_k=candidate_k,
                                            filters=filters, mode=mode)
        reranked = False
        if self.reranker is not None and candidates:
            candidates = self.reranker.rerank(question, candidates, top_n=top_k)
            reranked = True
        else:
            candidates = candidates[:top_k]

        if not candidates:
            latency = int((time.perf_counter() - started) * 1000)
            return AnswerResult(
                answer="No relevant content was found in the indexed documents.",
                evidence_sufficient=False,
                retrieval=RetrievalMeta(mode=mode, top_k=top_k, candidates=0, reranked=reranked, latency_ms=latency),
            )

        raw = self.generator.generate(question, candidates)
        kept, _dropped = validate_citations(raw.get("citations", []), candidates)
        latency = int((time.perf_counter() - started) * 1000)
        usage = raw.get("usage", {}) or {}
        return AnswerResult(
            answer=raw.get("answer", ""),
            citations=[Citation(**c) for c in kept],
            evidence_sufficient=bool(kept),
            retrieval=RetrievalMeta(mode=mode, top_k=top_k, candidates=len(candidates),
                                    reranked=reranked, latency_ms=latency),
            usage=Usage(model=usage.get("model"), prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0)),
        )


    def _retrieve(self, question: str, top_k: int, candidate_k: int, mode: str, filters):
        candidates = self.retriever.search(question, top_k=candidate_k, candidate_k=candidate_k,
                                           filters=filters, mode=mode)
        reranked = False
        if self.reranker is not None and candidates:
            candidates = self.reranker.rerank(question, candidates, top_n=top_k)
            reranked = True
        else:
            candidates = candidates[:top_k]
        return candidates, reranked

    def stream(self, question: str, *, top_k: int = 5, candidate_k: int = 40,
               mode: str = "hybrid", filters: dict | None = None):
        """Yield SSE-style events: one 'sources', many 'token', one 'done'."""
        if not hasattr(self.generator, "generate_stream"):
            raise TypeError("configured generator does not support streaming")
        candidates, reranked = self._retrieve(question, top_k, candidate_k, mode, filters)
        yield {"type": "sources", "data": {
            "mode": mode, "reranked": reranked,
            "sources": [{"chunk_id": c.id, "document_id": c.metadata.get("document_id"),
                         "page_number": c.metadata.get("page_number"), "score": c.score}
                        for c in candidates],
        }}
        if not candidates:
            yield {"type": "done", "data": {"evidence_sufficient": False}}
            return
        for fragment in self.generator.generate_stream(question, candidates):
            yield {"type": "token", "data": {"text": fragment}}
        yield {"type": "done", "data": {"evidence_sufficient": True}}
