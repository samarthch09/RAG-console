"""Cohere embedder, with the HTTP layer faked: no key or network needed."""
import json
import math

import httpx
import pytest

from app.integrations.cohere.embedder import CohereEmbedder, CohereEmbeddingError


def _client(responses, seen):
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request, body))
        status, payload = queue.pop(0)
        return httpx.Response(status, json=payload(body) if callable(payload) else payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _vectors(body, dim=4):
    return {"id": "x", "embeddings": {"float": [[3.0, 4.0] + [0.0] * (dim - 2) for _ in body["texts"]]}}


def _embedder(responses, seen, **kw):
    kw.setdefault("dim", 4)
    return CohereEmbedder(api_key="test-key", model="embed-v4.0", client=_client(responses, seen),
                          sleep=lambda s: seen.append(("slept", s)), **kw)


def test_passages_and_questions_use_their_input_types_and_are_normalised():
    seen = []
    emb = _embedder([(200, _vectors), (200, _vectors)], seen)
    docs = emb.embed(["alpha", "beta"])
    query = emb.embed_query("what is alpha?")

    (req, body1), (_, body2) = seen
    assert str(req.url) == "https://api.cohere.com/v2/embed"
    assert req.headers["authorization"] == "Bearer test-key"
    assert body1 == {"model": "embed-v4.0", "texts": ["alpha", "beta"], "input_type": "search_document",
                     "embedding_types": ["float"], "output_dimension": 4}
    assert body2["input_type"] == "search_query"
    assert docs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    assert math.isclose(sum(v * v for v in query), 1.0)


def test_batches_never_exceed_cohere_limit_of_96_texts():
    seen = []
    emb = _embedder([(200, _vectors)] * 3, seen, batch_size=500)
    assert len(emb.embed([f"t{i}" for i in range(200)])) == 200
    assert [len(body["texts"]) for _, body in seen] == [96, 96, 8]


def test_rate_limits_are_retried_with_backoff():
    seen = []
    emb = _embedder([(429, {"message": "too many requests"}), (503, {}), (200, _vectors)], seen)
    assert len(emb.embed(["a"])) == 1
    assert [s for kind, s in seen if kind == "slept"] == [2.0, 4.0]


def test_bad_requests_fail_with_the_reason():
    seen = []
    emb = _embedder([(400, {"message": "invalid output_dimension"})], seen)
    with pytest.raises(CohereEmbeddingError, match="HTTP 400.*invalid output_dimension"):
        emb.embed(["a"])


def test_wrong_vector_size_is_rejected():
    seen = []
    emb = _embedder([(200, lambda body: _vectors(body, dim=3))], seen)
    with pytest.raises(CohereEmbeddingError, match="wrong number or size"):
        emb.embed(["a"])


def test_missing_key_fails_before_any_request():
    emb = CohereEmbedder(api_key="", model="m", dim=4, client=_client([], []))
    emb._api_key = None
    with pytest.raises(CohereEmbeddingError, match="COHERE_API_KEY"):
        emb.embed(["a"])


def test_settings_default_to_cohere_embeddings_and_gemini_answers():
    from app.core.config import Settings
    s = Settings(_env_file=None)
    assert (s.embedder, s.generator) == ("cohere", "gemini")
    assert (s.cohere_embed_model, s.cohere_embed_dim) == ("embed-v4.0", 1024)


def test_provider_builds_the_cohere_embedder(monkeypatch):
    from app.api.v1 import providers
    from app.core.config import Settings
    monkeypatch.setattr("app.core.config.get_settings", lambda: Settings(_env_file=None, embedder="cohere"))
    providers.get_embedder.cache_clear()
    try:
        assert isinstance(providers.get_embedder(), CohereEmbedder)
    finally:
        providers.get_embedder.cache_clear()
