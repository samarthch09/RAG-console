# ADR 0003 — Modular RAG engine (hybrid retrieval, reranking, grounded answers)

## Status
Accepted — Milestone 3.

## Decision
Replace single-shot "embed → cosine → LLM" with composable, dependency-injected
components (`app/rag/`), each unit-testable offline:

- **Chunking** — fixed / recursive / sentence-aware / section-aware strategies,
  preserving chunk index, offsets, page and section metadata.
- **Hybrid retrieval** — dense (Qdrant) + sparse (dependency-free BM25-Okapi)
  fused with **Reciprocal Rank Fusion**; metadata/workspace/document filters.
- **Reranking** — `Reranker` protocol; a deterministic lexical (Jaccard)
  reranker ships as the testable default, with a cross-encoder swappable behind
  the same interface.
- **Grounded generation** — structured `AnswerResult` (answer, citations,
  retrieval metadata, token usage, `evidence_sufficient`). **Citation
  validation** drops any citation whose `chunk_id` was not retrieved or whose
  snippet is not grounded in the cited chunk — defense against hallucinated
  sources.
- **Streaming** — `pipeline.stream()` emits SSE `sources → token… → done`.

Provider adapters (`integrations/openai`, `integrations/qdrant`) import heavy
libraries lazily, so the module graph and CI stay offline; the live pipeline is
assembled in `api/v1/providers.py` and injected via `get_pipeline` (overridden
in tests).

## Verification
25 RAG tests: chunking strategies, BM25 ranking, RRF, hybrid fusion, lexical
rerank, citation validation (unknown + ungrounded dropped), full pipeline
(rerank + citation filtering + no-results), streaming event sequence, and
`/chat` + `/chat/stream` HTTP/SSE wiring. 37 tests total green.

## Follow-ups
Live hybrid currently wires dense + rerank; sparse-at-scale needs a persisted
BM25 index or per-workspace chunk load. Reranking was later measured and changed
(Jaccard replaced, cross-encoder added): see ADR-0004. Transactional ingestion lifecycle is tracked separately.
