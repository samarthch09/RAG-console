"""Document upload: the happy path, and that every failure leaves no orphaned vectors."""
import asyncio
import uuid

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.providers import get_chunk_store, get_embedder
from app.core.config import get_settings
from app.integrations.qdrant.chunk_store import QdrantChunkStore
from app.main import app
from app.models import Chunk, Document, IngestionJob
from app.models.enums import Role
from app.rag.embedding import HashingEmbedder

HANDBOOK = (b"# Remote work\nRemote employees receive a home-office stipend of 500 euros per year.\n"
            b"# Leave\nEveryone gets 25 days of paid annual leave, accrued monthly.\n")


def minimal_pdf(pages: list[str]) -> bytes:
    """A valid PDF with one line of Helvetica text per page (offsets computed, not faked)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def _register(client, email, org):
    return client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret", "full_name": "x", "organization_name": org,
    }).json()["data"]


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def store():
    s = QdrantChunkStore(QdrantClient(":memory:"), "test_chunks", 256)
    app.dependency_overrides[get_chunk_store] = lambda: s
    app.dependency_overrides[get_embedder] = lambda: HashingEmbedder(256)
    yield s
    app.dependency_overrides.pop(get_chunk_store, None)
    app.dependency_overrides.pop(get_embedder, None)


@pytest.fixture
def tenant(client, store):
    owner = _register(client, "owner@a.io", "OrgA")
    tok = owner["access_token"]
    org = client.get("/api/v1/organizations", headers=_h(tok)).json()["data"][0]["id"]
    ws = client.post(f"/api/v1/organizations/{org}/workspaces", json={"name": "Docs", "slug": "docs"},
                     headers=_h(tok)).json()["data"]["id"]
    return {"tok": tok, "org": org, "ws": ws, "base": f"/api/v1/organizations/{org}/workspaces/{ws}/documents"}


def _upload(client, t, name="handbook.md", data=HANDBOOK, tok=None):
    return client.post(t["base"], files={"file": (name, data)}, headers=_h(tok or t["tok"]))


def _db_counts(Session, doc_id):
    async def _run():
        async with Session() as s:
            chunks = (await s.execute(select(func.count()).select_from(Chunk)
                                      .where(Chunk.document_id == uuid.UUID(doc_id)))).scalar_one()
            job = (await s.execute(select(IngestionJob)
                                   .where(IngestionJob.document_id == uuid.UUID(doc_id)))).scalar_one_or_none()
            return chunks, job
    return asyncio.run(_run())


def test_upload_markdown_indexes_chunks_in_both_stores(client, tenant, store, Session):
    r = _upload(client, tenant)
    assert r.status_code == 201, r.text
    doc = r.json()["data"]
    assert doc["status"] == "indexed" and doc["chunk_count"] == 2 and doc["stage"] == "done"

    n_rows, job = _db_counts(Session, doc["id"])
    assert n_rows == 2 and job.status.value == "succeeded"
    assert store.count(uuid.UUID(doc["id"])) == 2

    hits = store.search(HashingEmbedder(256).embed(["home office stipend"])[0], 2,
                        {"workspace_id": tenant["ws"]})
    assert hits[0].metadata["section_title"] == "Remote work"
    assert hits[0].metadata["document_id"] == doc["id"]

    listed = client.get(tenant["base"], headers=_h(tenant["tok"])).json()["data"]
    assert [d["filename"] for d in listed] == ["handbook.md"]


def test_upload_pdf_keeps_page_numbers(client, tenant, store):
    r = _upload(client, tenant, "policy.pdf", minimal_pdf(["Expenses are reimbursed monthly.",
                                                           "Laptops are replaced every three years."]))
    assert r.status_code == 201, r.text
    doc = r.json()["data"]
    assert doc["page_count"] == 2 and doc["chunk_count"] == 2
    hits = store.search(HashingEmbedder(256).embed(["laptops replaced"])[0], 1, {"workspace_id": tenant["ws"]})
    assert hits[0].metadata["page_number"] == 2


def test_duplicate_upload_is_rejected(client, tenant):
    first = _upload(client, tenant).json()["data"]
    r = _upload(client, tenant, name="renamed.md")
    assert r.status_code == 409
    assert r.json()["error"]["details"]["document_id"] == first["id"]


@pytest.mark.parametrize("name,data,msg", [
    ("notes.docx", b"hello", "Unsupported file type"),
    ("empty.txt", b"", "empty"),
])
def test_rejected_before_anything_is_stored(client, tenant, Session, name, data, msg):
    r = _upload(client, tenant, name, data)
    assert r.status_code == 422 and msg in r.json()["error"]["message"]

    async def _n():
        async with Session() as s:
            return (await s.execute(select(func.count()).select_from(Document))).scalar_one()
    assert asyncio.run(_n()) == 0


def test_unreadable_pdf_is_marked_failed_at_extract(client, tenant, store, Session):
    r = _upload(client, tenant, "broken.pdf", b"%PDF-1.4 this is not really a pdf")
    assert r.status_code == 422
    doc_id = r.json()["error"]["details"]["document_id"]
    _, job = _db_counts(Session, doc_id)
    assert job.status.value == "failed" and job.stage == "extract" and job.error
    listed = client.get(tenant["base"], headers=_h(tenant["tok"])).json()["data"]
    assert listed[0]["status"] == "failed" and listed[0]["error"]


class _BrokenEmbedder(HashingEmbedder):
    def embed(self, texts):
        raise RuntimeError("embedding provider down")


def test_embedding_failure_marks_failed_and_retry_succeeds(client, tenant, store, Session):
    app.dependency_overrides[get_embedder] = lambda: _BrokenEmbedder(384)
    r = _upload(client, tenant)
    assert r.status_code == 502
    detail = r.json()["error"]["details"]
    assert detail["stage"] == "embed"
    n_rows, job = _db_counts(Session, detail["document_id"])
    assert n_rows == 0 and job.status.value == "failed" and "embedding provider down" in job.error
    assert store.count() == 0

    # The same file can be uploaded again once the provider is back.
    app.dependency_overrides[get_embedder] = lambda: HashingEmbedder(256)
    r = _upload(client, tenant)
    assert r.status_code == 201 and r.json()["data"]["status"] == "indexed"
    assert len(client.get(tenant["base"], headers=_h(tenant["tok"])).json()["data"]) == 1


class _HalfWrittenStore(QdrantChunkStore):
    """Writes the first point, then fails: a partial write that must be cleaned up."""

    def upsert(self, points):
        super().upsert(points[:1])
        raise ConnectionError("qdrant went away mid-upsert")


def test_partial_vector_write_is_cleaned_up(client, tenant, store, Session):
    broken = _HalfWrittenStore(store.client, store.collection, store.dim)
    app.dependency_overrides[get_chunk_store] = lambda: broken
    r = _upload(client, tenant)
    assert r.status_code == 502 and r.json()["error"]["details"]["stage"] == "index"
    n_rows, job = _db_counts(Session, r.json()["error"]["details"]["document_id"])
    assert n_rows == 0 and job.status.value == "failed"
    assert store.count() == 0


def test_commit_failure_after_indexing_removes_vectors(client, tenant, store, Session, monkeypatch):
    calls = {"n": 0}
    real_commit = AsyncSession.commit

    async def flaky_commit(self):
        calls["n"] += 1
        if calls["n"] == 2:   # 1: document created; 2: chunks + INDEXED; 3: marking it failed
            raise ConnectionError("database connection lost at commit")
        return await real_commit(self)

    # Registration and workspace creation also commit; start counting at the upload.
    monkeypatch.setattr(AsyncSession, "commit", flaky_commit)
    r = _upload(client, tenant)
    assert r.status_code == 502 and r.json()["error"]["details"]["stage"] == "commit"
    n_rows, job = _db_counts(Session, r.json()["error"]["details"]["document_id"])
    assert n_rows == 0 and job.status.value == "failed"
    assert store.count() == 0


class _NoDeleteStore(_HalfWrittenStore):
    def delete_document(self, document_id):
        raise ConnectionError("qdrant still down")


def test_failed_cleanup_is_recorded(client, tenant, store, Session):
    app.dependency_overrides[get_chunk_store] = lambda: _NoDeleteStore(store.client, store.collection, store.dim)
    r = _upload(client, tenant)
    assert r.status_code == 502
    _, job = _db_counts(Session, r.json()["error"]["details"]["document_id"])
    assert "vector cleanup failed" in job.error


def test_delete_removes_rows_and_vectors(client, tenant, store, Session):
    doc = _upload(client, tenant).json()["data"]
    r = client.delete(f"{tenant['base']}/{doc['id']}", headers=_h(tenant["tok"]))
    assert r.status_code == 204
    assert store.count() == 0
    assert _db_counts(Session, doc["id"]) == (0, None)
    assert client.get(f"{tenant['base']}/{doc['id']}", headers=_h(tenant["tok"])).status_code == 404


def test_delete_keeps_rows_when_vectors_cannot_be_deleted(client, tenant, store, Session):
    doc = _upload(client, tenant).json()["data"]
    app.dependency_overrides[get_chunk_store] = lambda: _NoDeleteStore(store.client, store.collection, store.dim)
    r = client.delete(f"{tenant['base']}/{doc['id']}", headers=_h(tenant["tok"]))
    assert r.status_code == 502
    assert _db_counts(Session, doc["id"])[0] == 2 and store.count() == 2


def test_too_large_is_rejected(client, tenant, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert _upload(client, tenant).status_code == 413


def test_viewer_cannot_upload_and_other_tenants_see_nothing(client, tenant, add_membership):
    viewer = _register(client, "viewer@a.io", "ViewerOrg")
    add_membership(viewer["user"]["id"], tenant["org"], Role.VIEWER)
    assert _upload(client, tenant, tok=viewer["access_token"]).status_code == 403
    assert client.get(tenant["base"], headers=_h(viewer["access_token"])).status_code == 200

    outsider = _register(client, "out@b.io", "OrgB")
    assert client.get(tenant["base"], headers=_h(outsider["access_token"])).status_code == 404
    assert _upload(client, tenant, tok=outsider["access_token"]).status_code == 404


def test_store_refuses_unscoped_search(store):
    with pytest.raises(ValueError):
        store.search([0.0] * 256, 5, {})
