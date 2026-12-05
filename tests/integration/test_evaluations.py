from pathlib import Path

import pytest

from app.api.v1.providers import get_pipeline
from app.evaluation.cli import build_offline_pipeline
from app.evaluation.dataset import load_corpus
from app.main import app
from app.models.enums import Role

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
def offline_pipeline():
    pipe = build_offline_pipeline(load_corpus(BENCH / "corpus.jsonl"))
    app.dependency_overrides[get_pipeline] = lambda: pipe
    yield pipe
    app.dependency_overrides.pop(get_pipeline, None)


@pytest.fixture
def tenant(client):
    owner = _register(client, "owner@a.io", "OrgA")
    tok = owner["access_token"]
    org = client.get("/api/v1/organizations", headers=_h(tok)).json()["data"][0]["id"]
    ws = client.post(f"/api/v1/organizations/{org}/workspaces", json={"name": "Eval", "slug": "eval"},
                     headers=_h(tok)).json()["data"]["id"]
    return {"tok": tok, "org": org, "ws": ws, "user": owner["user"],
            "base": f"/api/v1/organizations/{org}/workspaces/{ws}/evaluations"}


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
