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

## Amendment (M5): live hybrid retrieval, scoped chat, cited streaming
- **Live hybrid search.** The sparse half is now Postgres full-text search
  (`PostgresKeywordRetriever`: OR-ed content words, `ts_rank_cd`, a GIN index on
  `to_tsvector('english', text)`) instead of in-memory BM25, so keyword search
  covers every uploaded chunk without a second index to keep in sync. The dense
  half searches the platform's Qdrant collection, where the point id is the chunk
  id, so RRF fuses the two lists on the same ids.
- **Chat is scoped to a workspace**: `/organizations/{org}/workspaces/{ws}/chat`.
  Both retrievers refuse a search without a `workspace_id` filter rather than
  search everything.
- **Streaming cites sources.** The streamed answer is plain prose with `[n]`
  markers that refer to the numbered `sources` event; the `done` event carries the
  citations parsed from those markers, ignoring numbers that name no source. The
  earlier streaming path reused the JSON prompt, which would have streamed raw JSON.
- `GENERATOR=extractive` and `EMBEDDER=hashing` run the whole platform without an
  API key (quoting answers, lexical-fuzzy vectors), for demos and tests.

## Amendment (M6): BM25 inside Postgres
Measured on the real Kubernetes corpus (3,133 chunks, 40 questions), `ts_rank_cd`
gave keyword recall@5 of 0.30, while in-memory BM25 over the same chunks gave 0.51.
`ts_rank_cd` has no inverse document frequency, which a small corpus hides and a real
one does not. Options considered: a separate BM25 index (Elasticsearch, or an
in-process index rebuilt on upload) means a third store to keep consistent;
`pg_search`/ParadeDB is not available on managed Postgres such as Neon. Chosen:
compute BM25 in SQL. Each chunk stores its tsvector in a generated column with a
GIN index; per query, document frequencies are counted per workspace and only
chunks containing a query word are scored. Result: keyword recall@5 0.60, hybrid
0.61, about 35 ms per query. Document frequencies are recomputed per query; caching
them is a performance task for later.
