"""Gemini adapters, with the HTTP layer faked: no key or network needed."""
import json
import math

import httpx
import pytest

from app.integrations.gemini.embedder import GeminiEmbedder, GeminiEmbeddingError


def _fake(responses, seen):
    """A client that answers each POST with the next (status, body, headers) in `responses`."""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request, body))
        status, payload, headers = queue.pop(0)
        if callable(payload):
            payload = payload(body)
        return httpx.Response(status, json=payload, headers=headers or {})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _vectors(body, dim=4):
    return {"embeddings": [{"values": [3.0, 4.0] + [0.0] * (dim - 2)} for _ in body["requests"]]}


def _embedder(responses, seen, **kw):
    kw.setdefault("dim", 4)
    return GeminiEmbedder(api_key="test-key", model="gemini-embedding-001",
                          client=_fake(responses, seen), sleep=lambda s: seen.append(("slept", s)), **kw)


def test_passages_and_questions_use_their_task_types_and_are_normalised():
    seen = []
    emb = _embedder([(200, _vectors, None), (200, _vectors, None)], seen)
    docs = emb.embed(["alpha", "beta"])
    query = emb.embed_query("what is alpha?")

    (req1, body1), (_, body2) = seen
    assert req1.url.path.endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert req1.headers["x-goog-api-key"] == "test-key"
    assert "key=" not in str(req1.url)  # never in the URL, where logs would keep it
    assert {r["taskType"] for r in body1["requests"]} == {"RETRIEVAL_DOCUMENT"}
    assert body2["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert body1["requests"][0]["outputDimensionality"] == 4
    assert docs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    assert math.isclose(sum(v * v for v in query), 1.0)


def test_texts_are_sent_in_batches():
    seen = []
    emb = _embedder([(200, _vectors, None)] * 3, seen, batch_size=2)
    assert len(emb.embed(["a", "b", "c", "d", "e"])) == 5
    assert [len(body["requests"]) for _, body in seen] == [2, 2, 1]


def test_rate_limits_are_retried_honouring_retry_after():
    seen = []
    emb = _embedder([(429, {"error": "slow down"}, {"retry-after": "7"}), (503, {}, None),
                     (200, _vectors, None)], seen)
    assert len(emb.embed(["a"])) == 1
    assert [s for kind, s in seen if kind == "slept"] == [7.0, 4.0]  # backoff still doubles past a Retry-After


def test_google_retry_delay_is_honoured():
    seen = []
    quota = {"error": {"code": 429, "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo",
                                                   "retryDelay": "12s"}]}}
    emb = _embedder([(429, quota, None), (200, _vectors, None)], seen)
    assert len(emb.embed(["a"])) == 1
    assert [s for kind, s in seen if kind == "slept"] == [12.0]


def test_daily_quota_fails_at_once_instead_of_retrying_for_hours():
    seen = []
    quota = {"error": {"code": 429, "details": [{"retryDelay": "67816s"}]}}
    emb = _embedder([(429, quota, None)], seen)
    with pytest.raises(GeminiEmbeddingError, match=r"resets in about 18.8 h"):
        emb.embed(["a"])
    assert not [s for kind, s in seen if kind == "slept"]


def test_client_errors_are_not_retried():
    seen = []
    emb = _embedder([(400, {"error": "bad request"}, None)], seen)
    with pytest.raises(GeminiEmbeddingError, match="HTTP 400"):
        emb.embed(["a"])
    assert len(seen) == 1


def test_wrong_vector_size_is_rejected():
    seen = []
    emb = _embedder([(200, lambda body: _vectors(body, dim=3), None)], seen)
    with pytest.raises(GeminiEmbeddingError, match="wrong number or size"):
        emb.embed(["a"])


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.setattr("app.integrations.gemini.embedder.get_settings",
                        lambda: type("S", (), {"gemini_embed_model": "m", "gemini_embed_dim": 4,
                                               "gemini_embed_batch": 8, "gemini_api_key": None})())
    with pytest.raises(GeminiEmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbedder().embed(["a"])


def test_dense_retriever_embeds_questions_as_queries():
    from app.integrations.qdrant.chunk_store import StoreDenseRetriever

    class Store:
        def search(self, vector, top_k, filters):
            return [vector]

    class Embedder:
        def embed(self, texts):
            raise AssertionError("questions must go through embed_query")

        def embed_query(self, text):
            return [1.0]

    assert StoreDenseRetriever(Store(), Embedder()).search("q", filters={"workspace_id": "w"}) == [[1.0]]


def test_gemini_answerer_points_the_openai_client_at_google(monkeypatch):
    from app.core.config import Settings
    from app.integrations.openai import answerer

    settings = Settings(_env_file=None, gemini_api_key="g-key", gemini_chat_model="gemini-x")
    monkeypatch.setattr(answerer, "get_settings", lambda: settings)
    client = answerer.OpenAIAnswerer.for_gemini()._client()
    assert str(client.base_url) == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert client.api_key == "g-key"
    assert client.timeout == 60 and client.max_retries == 2
    assert answerer.OpenAIAnswerer.for_gemini()._model == "gemini-x"


def test_settings_accept_gemini():
    from app.core.config import Settings
    s = Settings(_env_file=None, embedder="gemini", generator="gemini")
    assert (s.gemini_embed_model, s.gemini_embed_dim) == ("gemini-embedding-001", 768)
