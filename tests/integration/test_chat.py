from app.api.v1.providers import get_pipeline
from app.main import app
from app.rag.generation.schema import AnswerResult, Citation, RetrievalMeta


class _FakePipeline:
    def answer(self, question, top_k=5, mode="hybrid", **_):
        return AnswerResult(
            answer="Escalate within 15 minutes.",
            citations=[Citation(chunk_id="c1", document_id="runbook", page_number=3, score=0.9)],
            retrieval=RetrievalMeta(mode=mode, top_k=top_k, candidates=1, reranked=True, latency_ms=2),
        )

    def stream(self, question, top_k=5, mode="hybrid", **_):
        yield {"type": "sources", "data": {"sources": [{"chunk_id": "c1"}]}}
        for t in ["Escalate ", "in 15m"]:
            yield {"type": "token", "data": {"text": t}}
        yield {"type": "done", "data": {"evidence_sufficient": True}}


def _token(client):
    return client.post("/api/v1/auth/register", json={
        "email": "u@index.io", "password": "supersecret", "full_name": "u", "organization_name": "Acme",
    }).json()["data"]["access_token"]


def test_chat_requires_auth(client):
    assert client.post("/api/v1/chat", json={"question": "hi"}).status_code == 401


def test_chat_returns_grounded_answer(client):
    app.dependency_overrides[get_pipeline] = lambda: _FakePipeline()
    try:
        tok = _token(client)
        r = client.post("/api/v1/chat", json={"question": "P1 escalation?", "top_k": 3, "mode": "hybrid"},
                        headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        assert "15 minutes" in data["answer"]
        assert data["citations"][0]["chunk_id"] == "c1"
        assert data["retrieval"]["reranked"] is True
    finally:
        app.dependency_overrides.pop(get_pipeline, None)


def test_chat_stream_emits_sse_events(client):
    app.dependency_overrides[get_pipeline] = lambda: _FakePipeline()
    try:
        tok = _token(client)
        r = client.post("/api/v1/chat/stream", json={"question": "P1 escalation?"},
                        headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.text
        assert "event: sources" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "in 15m" in body
    finally:
        app.dependency_overrides.pop(get_pipeline, None)
