# ADR 0001 — Backend foundation, data model, and persistence split

## Status
Accepted — Milestone 1.

## Context
Index began as a single-tenant RAG demo with all logic in `main.py` and Qdrant
as the only datastore. The enterprise target requires multi-tenant state,
auditable history, and evaluation records that a vector DB cannot model.

## Decision
1. **Modular `app/` package** (`core`, `db`, `models`, `schemas`, `api`) replacing
   the monolith incrementally. The existing `main.py` app stays running until
   endpoints are migrated under `app/api/v1`.
2. **Two-store split:** PostgreSQL is the transactional source of truth for all
   application metadata (users, orgs, workspaces, documents, chunks, jobs,
   conversations, usage, audit, evaluation). Qdrant stores only vectors; each
   `chunks.vector_id` links a row to its Qdrant point for reconciliation.
3. **SQLAlchemy 2.0 typed models + Alembic.** Portable column types
   (`Uuid`, `JSON`) so the schema is testable on in-memory SQLite in CI while
   running on Postgres in prod.
4. **Auth primitives:** `pbkdf2_sha256` password hashing (bcrypt kept for
   verification) and PyJWT access/refresh tokens with `type` + `jti` claims.

## Consequences
- A partially failed ingestion can be reconciled: orphaned Qdrant points are
  detectable via the `chunks` table (the main consistency risk of a two-store design).
- CI verifies schema validity offline (no Postgres needed) — see
  `tests/unit/test_models.py`.
- The initial migration (`app/migrations/versions/d7ed5063facd_initial_schema.py`)
  was generated against PostgreSQL 16 and verified with an upgrade → downgrade →
  upgrade round trip and `alembic check` (no drift from the models). Its downgrade
  also drops the Postgres enum types, which autogenerate omits.

## Amendment (M5): slimmer schema
The first schema had 20 tables, 8 of which nothing read or wrote
(knowledge bases, document versions, conversations, messages, citations,
query history, API usage, audit events). Migration `46a52c895b80` drops them.
Documents belong straight to a workspace, and `chunks.workspace_id` is
stored on each chunk so keyword search can filter by tenant without a join.
The Qdrant point id is the chunk id, so `chunks.vector_id` is gone too.
Tables come back when a feature needs them, not before.
