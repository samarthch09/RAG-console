"""End-to-end RAG pipeline: retrieve -> (rerank) -> generate -> validate citations."""
from __future__ import annotations

import time

from app.rag.generation.citations import validate_citations
from app.rag.generation.generator import LLMAnswerer, cited_sources
from app.rag.generation.schema import AnswerResult, Citation, RetrievalMeta, Usage
from app.rag.reranking.base import Reranker
from app.rag.retrieval.base import HybridRetriever
from app.rag.types import RetrievedChunk


class RagPipeline:
    def __init__(self, retriever: HybridRetriever, generator: LLMAnswerer, reranker: Reranker | None = None):
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker

    def retrieve(self, question: str, *, top_k: int = 5, candidate_k: int = 40, mode: str = "hybrid",
                 filters: dict | None = None, rerank: bool = True) -> tuple[list[RetrievedChunk], bool]:
        """Retrieval stage only (no LLM). Returns (top_k chunks, whether they were reranked).

        Public so the evaluation harness can score retrieval independently of generation."""
        candidates = self.retriever.search(question, top_k=candidate_k, candidate_k=candidate_k,
                                           filters=filters, mode=mode)
        if rerank and self.reranker is not None and candidates:
            return self.reranker.rerank(question, candidates, top_n=top_k), True
        return candidates[:top_k], False

    def compose(self, question: str, candidates: list[RetrievedChunk], *, mode: str, top_k: int,
                reranked: bool, started: float | None = None) -> AnswerResult:
        """Generation stage: answer from already-retrieved chunks and validate citations."""
        started = time.perf_counter() if started is None else started
        if not candidates:
            return AnswerResult(
                answer="No relevant content was found in the indexed documents.",
                evidence_sufficient=False,
                retrieval=RetrievalMeta(mode=mode, top_k=top_k, candidates=0, reranked=reranked,
                                        latency_ms=int((time.perf_counter() - started) * 1000)),
            )
        raw = self.generator.generate(question, candidates)
        kept, _dropped = validate_citations(raw.get("citations", []), candidates)
        usage = raw.get("usage", {}) or {}
        return AnswerResult(
            answer=raw.get("answer", ""),
            citations=[Citation(**c) for c in kept],
            evidence_sufficient=bool(kept),
            retrieval=RetrievalMeta(mode=mode, top_k=top_k, candidates=len(candidates), reranked=reranked,
                                    latency_ms=int((time.perf_counter() - started) * 1000)),
            usage=Usage(model=usage.get("model"), prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0)),
        )

    def answer(self, question: str, *, top_k: int = 5, candidate_k: int = 40,
               mode: str = "hybrid", filters: dict | None = None, rerank: bool = True) -> AnswerResult:
        started = time.perf_counter()
        candidates, reranked = self.retrieve(question, top_k=top_k, candidate_k=candidate_k,
                                             mode=mode, filters=filters, rerank=rerank)
        return self.compose(question, candidates, mode=mode, top_k=top_k, reranked=reranked, started=started)

    def stream(self, question: str, *, top_k: int = 5, candidate_k: int = 40,
               mode: str = "hybrid", filters: dict | None = None):
        """Yield SSE-style events: one 'sources', many 'token', one 'done'."""
        if not hasattr(self.generator, "generate_stream"):
            raise TypeError("configured generator does not support streaming")
        candidates, reranked = self.retrieve(question, top_k=top_k, candidate_k=candidate_k,
                                             mode=mode, filters=filters)
        yield {"type": "sources", "data": {
            "mode": mode, "reranked": reranked,
            "sources": [{"n": n, "chunk_id": c.id, "document_id": c.metadata.get("document_id"),
                         "filename": c.metadata.get("filename"), "page_number": c.metadata.get("page_number"),
                         "section_title": c.metadata.get("section_title"), "score": c.score,
                         "text": c.text}
                        for n, c in enumerate(candidates, 1)],
        }}
        if not candidates:
            yield {"type": "done", "data": {"evidence_sufficient": False, "citations": []}}
            return
        parts: list[str] = []
        for fragment in self.generator.generate_stream(question, candidates):
            parts.append(fragment)
            yield {"type": "token", "data": {"text": fragment}}
        citations = cited_sources("".join(parts), candidates)
        yield {"type": "done", "data": {"evidence_sufficient": bool(citations), "citations": citations}}
