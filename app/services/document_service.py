"""Document ingestion for a workspace: extract, chunk, embed, store, index.

Consistency rule: a vector exists in Qdrant only if its chunk row is committed
in Postgres. Chunks are flushed (not committed), vectors upserted, and only
then is the transaction committed. If any step fails, the transaction rolls
back and the document's vectors are deleted by document_id; the document and
its job are then marked FAILED with the stage and error. If that cleanup call
itself fails, the job error says so; the M8 reconciliation job sweeps these.

Ingestion runs inside the request for now (blocking work in a threadpool).
M8 moves it to a retry-safe worker."""
from __future__ import annotations

import hashlib
import logging
import uuid

from sqlalchemy import delete, desc, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import AppError, ConflictError, NotFoundError, ValidationError
from app.ingestion.extract import SUPPORTED, ExtractionError, chunk_pages, extract, file_type
from app.integrations.qdrant.chunk_store import ChunkPoint, QdrantChunkStore
from app.models import Chunk, Document, IngestionJob
from app.models.enums import DocumentStatus, JobStatus

log = logging.getLogger(__name__)


class IngestionFailed(AppError):
    status_code, code, message = 502, "ingestion_failed", "The document could not be indexed."


async def upload(db: AsyncSession, store: QdrantChunkStore, embedder, *, workspace_id: uuid.UUID,
                 user_id: uuid.UUID, filename: str, data: bytes) -> Document:
    try:
        ext = file_type(filename)
    except ExtractionError as exc:
        raise ValidationError(str(exc)) from exc
    if not data:
        raise ValidationError("The file is empty.")
    digest = hashlib.sha256(data).hexdigest()

    existing = (await db.execute(select(Document).where(
        Document.workspace_id == workspace_id, Document.content_hash == digest))).scalar_one_or_none()
    if existing is not None:
        if existing.status != DocumentStatus.FAILED:
            raise ConflictError("This file is already in the workspace.",
                                details={"document_id": str(existing.id)})
        await _remove(db, store, existing)   # a failed upload may be retried

    doc = Document(workspace_id=workspace_id, filename=filename[:512], content_hash=digest,
                   mime_type=SUPPORTED[ext], size_bytes=len(data), chunk_count=0,
                   status=DocumentStatus.PROCESSING, created_by=user_id)
    db.add(doc)
    await db.flush()
    job = IngestionJob(document_id=doc.id, status=JobStatus.RUNNING, stage="extract", attempts=1)
    db.add(job)
    try:
        await db.commit()
    except IntegrityError as exc:   # the same file uploaded concurrently
        await db.rollback()
        raise ConflictError("This file is already in the workspace.") from exc
    doc_id, job_id = doc.id, job.id

    stage = "extract"
    try:
        pages = await run_in_threadpool(extract, filename, data)
        specs = chunk_pages(filename, pages)
        if not specs:
            raise ExtractionError("No extractable text.")
        stage = "embed"
        vectors = await run_in_threadpool(embedder.embed, [s.text for s in specs])
        if len(vectors) != len(specs) or any(len(v) != store.dim for v in vectors):
            raise RuntimeError("embedder returned the wrong number or size of vectors")
        stage = "store"
        rows = [Chunk(id=uuid.uuid4(), document_id=doc_id, workspace_id=workspace_id,
                      chunk_index=s.chunk_index, page_number=s.page_number,
                      section_title=(s.section_title or None) and s.section_title[:512],
                      char_start=s.char_start, char_end=s.char_end, text=s.text) for s in specs]
        db.add_all(rows)
        await db.flush()
        stage = "index"
        points = [ChunkPoint(id=r.id, vector=v, workspace_id=workspace_id, document_id=doc_id,
                             chunk_index=r.chunk_index, text=r.text, page_number=r.page_number,
                             section_title=r.section_title, filename=doc.filename)
                  for r, v in zip(rows, vectors)]
        await run_in_threadpool(store.upsert, points)
        stage = "commit"
        doc.status, doc.chunk_count = DocumentStatus.INDEXED, len(rows)
        doc.page_count = len(pages) if ext == ".pdf" else None
        job.status, job.stage = JobStatus.SUCCEEDED, "done"
        await db.commit()
    except Exception as exc:
        await _fail(db, store, doc_id, job_id, stage, exc)
        if isinstance(exc, ExtractionError):
            raise ValidationError(str(exc), details={"document_id": str(doc_id)}) from exc
        raise IngestionFailed(details={"document_id": str(doc_id), "stage": stage}) from exc
    return doc


async def _fail(db: AsyncSession, store: QdrantChunkStore, doc_id, job_id, stage: str, exc: Exception):
    await db.rollback()
    error = f"{type(exc).__name__}: {exc}"[:1000]
    try:
        await run_in_threadpool(store.delete_document, doc_id)
    except Exception:
        log.exception("vector cleanup failed for document %s", doc_id)
        error += " | vector cleanup failed; left for reconciliation"
    log.warning("ingestion of document %s failed at %s: %s", doc_id, stage, error)
    await db.execute(update(Document).where(Document.id == doc_id).values(status=DocumentStatus.FAILED))
    await db.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(
        status=JobStatus.FAILED, stage=stage, error=error))
    await db.commit()


async def _remove(db: AsyncSession, store: QdrantChunkStore, doc: Document) -> None:
    """Vectors first: if Qdrant is down the rows stay, so nothing is orphaned and the
    delete can be retried."""
    try:
        await run_in_threadpool(store.delete_document, doc.id)
    except Exception as exc:
        raise IngestionFailed("The document's vectors could not be deleted; try again.",
                              details={"document_id": str(doc.id)}) from exc
    # Explicit deletes (not only FK cascades) so SQLite test databases behave like Postgres.
    await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    await db.execute(delete(IngestionJob).where(IngestionJob.document_id == doc.id))
    await db.delete(doc)
    await db.flush()


async def delete_document(db: AsyncSession, store: QdrantChunkStore, workspace_id: uuid.UUID,
                          document_id: uuid.UUID) -> None:
    doc = await get_document(db, workspace_id, document_id)
    await _remove(db, store, doc)
    await db.commit()


async def get_document(db: AsyncSession, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    doc = await db.get(Document, document_id)
    if doc is None or doc.workspace_id != workspace_id:
        raise NotFoundError("Document not found.")
    return doc


async def list_documents(db: AsyncSession, workspace_id: uuid.UUID) -> list[tuple[Document, IngestionJob | None]]:
    docs = (await db.execute(select(Document).where(Document.workspace_id == workspace_id)
                             .order_by(desc(Document.created_at), Document.filename))).scalars().all()
    jobs: dict[uuid.UUID, IngestionJob] = {}
    if docs:
        rows = (await db.execute(select(IngestionJob).where(
            IngestionJob.document_id.in_([d.id for d in docs])).order_by(IngestionJob.created_at))).scalars()
        for j in rows:
            jobs[j.document_id] = j   # latest wins
    return [(d, jobs.get(d.id)) for d in docs]


async def latest_job(db: AsyncSession, document_id: uuid.UUID) -> IngestionJob | None:
    return (await db.execute(select(IngestionJob).where(IngestionJob.document_id == document_id)
                             .order_by(desc(IngestionJob.created_at)).limit(1))).scalar_one_or_none()
