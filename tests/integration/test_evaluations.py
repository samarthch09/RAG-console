import asyncio
import datetime as dt
import uuid
from pathlib import Path

import pytest

from app.api.v1.providers import get_pipeline
from app.evaluation.cli import build_offline_pipeline
from app.evaluation.dataset import load_corpus
from app.main import app
from app.models import EvaluationRun
from app.models.enums import EvalRunStatus, Role
from app.rag.types import RetrievedChunk
from app.services import eval_service

BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "halcyon-handbook"
ITEMS = [
    {"id": "q1", "question": "What does error HX-4012 mean?", "relevant_ids": ["api-02"],
     "expected_answer": "The request signature has expired.", "type": "keyword"},
    {"id": "q2", "question": "Can I ship code to production on a Friday evening?", "relevant_ids": ["dep-01"],
     "type": "paraphrase"},
]


def _register(client, email, org):
    return client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret", "full_name": "x", "organization_name": org,
    }).json()["data"]


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def tenant(client):
    owner = _register(client, "owner@a.io", "OrgA")
    tok = owner["access_token"]
    org = client.get("/api/v1/organizations", headers=_h(tok)).json()["data"][0]["id"]
    ws = client.post(f"/api/v1/organizations/{org}/workspaces", json={"name": "Eval", "slug": "eval"},
                     headers=_h(tok)).json()["data"]["id"]
    return {"tok": tok, "org": org, "ws": ws, "user": owner["user"],
            "base": f"/api/v1/organizations/{org}/workspaces/{ws}/evaluations"}


@pytest.fixture
def offline_pipeline(tenant):
    """Benchmark corpus tagged as the tenant's workspace, plus one foreign chunk that
    matches q1 better than anything else but belongs to another workspace."""
    corpus = load_corpus(BENCH / "corpus.jsonl")
    for c in corpus:
        c.metadata["workspace_id"] = tenant["ws"]
    corpus.append(RetrievedChunk("foreign-secret", "Error HX-4012 means: OTHER TENANT CONFIDENTIAL DATA.", 0.0,
                                 {"workspace_id": str(uuid.uuid4())}))
    pipe = build_offline_pipeline(corpus)
    app.dependency_overrides[get_pipeline] = lambda: pipe
    yield pipe
    app.dependency_overrides.pop(get_pipeline, None)


def _create(client, t, name="smoke"):
    return client.post(f"{t['base']}/datasets", json={"name": name, "items": ITEMS}, headers=_h(t["tok"]))


def test_dataset_run_and_drilldown(client, tenant, offline_pipeline):
    r = _create(client, tenant)
    assert r.status_code == 201, r.text
    ds = r.json()["data"]
    assert ds["item_count"] == 2

    listed = client.get(f"{tenant['base']}/datasets", headers=_h(tenant["tok"])).json()["data"]
    assert [d["item_count"] for d in listed] == [2]

    r = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs",
                    json={"mode": "hybrid", "top_k": 5, "generate": True}, headers=_h(tenant["tok"]))
    assert r.status_code == 201, r.text
    run = r.json()["data"]
    assert run["status"] == "completed" and run["completed_at"]
    assert run["metrics"]["n"] == 2 and 0 <= run["metrics"]["recall@5"] <= 1
    assert set(run["metrics_by_type"]) == {"keyword", "paraphrase"}

    detail = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs/{run['id']}",
                        headers=_h(tenant["tok"])).json()["data"]
    assert len(detail["results"]) == 2
    first = detail["results"][0]
    assert first["external_id"] == "q1" and first["retrieved_ids"][0] == "api-02"
    assert "mrr" in first["scores"] and first["answer"]

    runs = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs", headers=_h(tenant["tok"])).json()["data"]
    assert [x["id"] for x in runs] == [run["id"]]


def test_duplicate_dataset_name_conflicts(client, tenant):
    assert _create(client, tenant).status_code == 201
    r = _create(client, tenant)
    assert r.status_code == 409 and r.json()["error"]["code"] == "conflict"


def test_invalid_payloads_rejected(client, tenant):
    bad = {"name": "x", "items": [{"question": "q", "relevant_ids": []}]}
    assert client.post(f"{tenant['base']}/datasets", json=bad, headers=_h(tenant["tok"])).status_code == 422
    dup = {"name": "y", "items": [ITEMS[0], ITEMS[0]]}
    assert client.post(f"{tenant['base']}/datasets", json=dup, headers=_h(tenant["tok"])).status_code == 422


def test_viewer_can_read_but_not_create_or_run(client, tenant, add_membership, offline_pipeline):
    ds = _create(client, tenant).json()["data"]
    viewer = _register(client, "viewer@c.io", "OrgC")
    add_membership(viewer["user"]["id"], tenant["org"], Role.VIEWER)
    vh = _h(viewer["access_token"])
    assert client.get(f"{tenant['base']}/datasets", headers=vh).status_code == 200
    assert client.post(f"{tenant['base']}/datasets", json={"name": "v", "items": ITEMS},
                       headers=vh).status_code == 403
    assert client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={}, headers=vh).status_code == 403


def test_cross_tenant_access_is_hidden(client, tenant):
    ds = _create(client, tenant).json()["data"]
    other = _register(client, "owner@b.io", "OrgB")
    oh = _h(other["access_token"])
    # not a member of OrgA -> 404
    assert client.get(f"{tenant['base']}/datasets", headers=oh).status_code == 404
    # a member of OrgB pointing OrgB's path at OrgA's workspace -> 404
    b_org = client.get("/api/v1/organizations", headers=oh).json()["data"][0]["id"]
    r = client.get(f"/api/v1/organizations/{b_org}/workspaces/{tenant['ws']}/evaluations/datasets/{ds['id']}/runs",
                   headers=oh)
    assert r.status_code == 404


def test_failed_run_is_recorded(client, tenant):
    class _Broken:
        def retrieve(self, *a, **k):
            raise RuntimeError("vector store unavailable")

    app.dependency_overrides[get_pipeline] = lambda: _Broken()
    try:
        ds = _create(client, tenant).json()["data"]
        r = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={}, headers=_h(tenant["tok"]))
        assert r.status_code == 201
        run = r.json()["data"]
        assert run["status"] == "failed" and "vector store unavailable" in run["error"]
    finally:
        app.dependency_overrides.pop(get_pipeline, None)


def test_candidate_k_must_cover_top_k(client, tenant):
    ds = _create(client, tenant).json()["data"]
    r = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={"top_k": 10, "candidate_k": 5},
                    headers=_h(tenant["tok"]))
    assert r.status_code == 422


def test_run_never_retrieves_other_workspaces_chunks(client, tenant, offline_pipeline):
    ds = _create(client, tenant).json()["data"]
    run = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={"generate": True, "top_k": 5},
                      headers=_h(tenant["tok"])).json()["data"]
    detail = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs/{run['id']}", headers=_h(tenant["tok"]))
    body = detail.text
    assert "foreign-secret" not in body and "OTHER TENANT" not in body
    assert run["config"]["filters"] == {"workspace_id": tenant["ws"]}


def test_unscoped_chunks_fail_closed(client, tenant):
    """Chunks without a workspace tag (as in the live index today) are never returned."""
    app.dependency_overrides[get_pipeline] = lambda: build_offline_pipeline(load_corpus(BENCH / "corpus.jsonl"))
    try:
        ds = _create(client, tenant).json()["data"]
        run = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={}, headers=_h(tenant["tok"]))
        assert run.json()["data"]["metrics"]["recall@5"] == 0.0
    finally:
        app.dependency_overrides.pop(get_pipeline, None)


def test_rerank_without_reranker_is_rejected(client, tenant, offline_pipeline):
    offline_pipeline.reranker = None
    ds = _create(client, tenant).json()["data"]
    r = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={"rerank": True}, headers=_h(tenant["tok"]))
    assert r.status_code == 422 and "no reranker" in r.json()["error"]["message"]


def test_failure_while_saving_results_marks_run_failed(client, tenant, offline_pipeline, monkeypatch):
    def _boom(**_):
        raise RuntimeError("disk full")

    monkeypatch.setattr(eval_service, "EvaluationResult", _boom)
    ds = _create(client, tenant).json()["data"]
    run = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={}, headers=_h(tenant["tok"])).json()["data"]
    assert run["status"] == "failed" and "disk full" in run["error"]
    listed = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs", headers=_h(tenant["tok"])).json()["data"]
    assert listed[0]["status"] == "failed"


def test_stale_running_run_is_reported_failed(client, tenant, Session):
    ds = _create(client, tenant).json()["data"]
    old = dt.datetime.now(dt.timezone.utc) - eval_service.STALE_AFTER - dt.timedelta(minutes=1)

    async def _seed():
        async with Session() as s:
            run = EvaluationRun(dataset_id=uuid.UUID(ds["id"]), status=EvalRunStatus.RUNNING, created_at=old)
            s.add(run)
            await s.commit()
            return str(run.id)

    run_id = asyncio.run(_seed())
    r = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs/{run_id}", headers=_h(tenant["tok"])).json()["data"]
    assert r["status"] == "failed" and "did not finish" in r["error"]


def test_results_keep_upload_order(client, tenant, offline_pipeline):
    items = [{"id": f"q{i}", "question": f"question {i} about HX-4012", "relevant_ids": ["api-02"]}
             for i in range(12)]
    ds = client.post(f"{tenant['base']}/datasets", json={"name": "order", "items": items},
                     headers=_h(tenant["tok"])).json()["data"]
    run = client.post(f"{tenant['base']}/datasets/{ds['id']}/runs", json={}, headers=_h(tenant["tok"])).json()["data"]
    detail = client.get(f"{tenant['base']}/datasets/{ds['id']}/runs/{run['id']}",
                        headers=_h(tenant["tok"])).json()["data"]
    assert [r["external_id"] for r in detail["results"]] == [f"q{i}" for i in range(12)]


def _seed_chunks(Session, ws_id, filename, texts):
    from app.models import Chunk, Document
    from app.models.enums import DocumentStatus

    async def _run():
        async with Session() as s:
            d = Document(workspace_id=uuid.UUID(ws_id), filename=filename, content_hash=uuid.uuid4().hex,
                         size_bytes=1, chunk_count=len(texts), status=DocumentStatus.INDEXED)
            s.add(d)
            await s.flush()
            rows = [Chunk(document_id=d.id, workspace_id=d.workspace_id, chunk_index=i, text=t)
                    for i, t in enumerate(texts)]
            s.add_all(rows)
            await s.commit()
            return [str(r.id) for r in rows]
    return asyncio.run(_run())


def test_relevant_refs_resolve_to_chunk_ids_in_this_workspace(client, tenant, Session):
    ids = _seed_chunks(Session, tenant["ws"], "pods.md", [
        "Pods are the smallest deployable units\nof computing in Kubernetes.",
        "A Pod can contain init containers.",
    ])
    _seed_chunks(Session, tenant["ws"], "other.md", ["Unrelated text here."])
    item = {"id": "p1", "question": "What is a Pod?",
            "relevant_refs": [{"filename": "pods.md", "quote": "smallest deployable units of computing"}]}
    r = client.post(f"{tenant['base']}/datasets", json={"name": "refs", "items": [item]}, headers=_h(tenant["tok"]))
    assert r.status_code == 201, r.text
    ds = r.json()["data"]["id"]

    async def _stored():
        from sqlalchemy import select
        from app.models import EvaluationItem
        async with Session() as s:
            return (await s.execute(select(EvaluationItem.relevant_chunk_ids)
                                    .where(EvaluationItem.dataset_id == uuid.UUID(ds)))).scalar_one()
    assert asyncio.run(_stored()) == [ids[0]]   # matched across the line break, not the other chunk


def test_unresolvable_refs_are_rejected_with_reasons(client, tenant, Session):
    _seed_chunks(Session, tenant["ws"], "pods.md", ["Pods are the smallest deployable units."])
    items = [{"id": "a", "question": "q?", "relevant_refs": [{"filename": "pods.md", "quote": "not in the text at all"}]},
             {"id": "b", "question": "q?", "relevant_refs": [{"filename": "missing.md", "quote": "anything at all"}]}]
    r = client.post(f"{tenant['base']}/datasets", json={"name": "bad", "items": items}, headers=_h(tenant["tok"]))
    assert r.status_code == 422
    problems = r.json()["error"]["details"]["problems"]
    assert problems == ["item a: pods.md: quote not found", "item b: missing.md: no such file in this workspace"]
    listed = client.get(f"{tenant['base']}/datasets", headers=_h(tenant["tok"])).json()["data"]
    assert listed == []


def test_refs_never_resolve_to_another_workspace(client, tenant, Session):
    other_ws = client.post(f"/api/v1/organizations/{tenant['org']}/workspaces", json={"name": "O", "slug": "other"},
                           headers=_h(tenant["tok"])).json()["data"]["id"]
    _seed_chunks(Session, other_ws, "pods.md", ["Pods are the smallest deployable units."])
    item = {"question": "q?", "relevant_refs": [{"filename": "pods.md", "quote": "smallest deployable units"}]}
    r = client.post(f"{tenant['base']}/datasets", json={"name": "x", "items": [item]}, headers=_h(tenant["tok"]))
    assert r.status_code == 422


def test_item_needs_some_relevance(client, tenant):
    r = client.post(f"{tenant['base']}/datasets", json={"name": "x", "items": [{"question": "q?"}]},
                    headers=_h(tenant["tok"]))
    assert r.status_code == 422
