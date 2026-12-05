from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.bm25 import BM25
from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.types import RetrievedChunk


def _docs():
    return [
        RetrievedChunk("1", "the quick brown fox jumps", 0, {"document_id": "d1"}),
        RetrievedChunk("2", "a lazy dog sleeps all day", 0, {"document_id": "d1"}),
        RetrievedChunk("3", "quick foxes are clever animals", 0, {"document_id": "d2"}),
    ]


def test_bm25_ranks_relevant_first():
    bm = BM25(_docs())
    res = bm.search("quick fox", top_k=3)
    assert res[0].id in {"1", "3"}
    assert all(r.score > 0 for r in res)


def test_rrf_rewards_agreement():
    a = [RetrievedChunk("x", "x", 0.9), RetrievedChunk("y", "y", 0.8)]
    b = [RetrievedChunk("y", "y", 0.95), RetrievedChunk("x", "x", 0.7)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    # y is rank0 in b and rank1 in a; x is rank0 in a and rank1 in b -> near tie, both present
    assert {c.id for c in fused} == {"x", "y"}


class _FakeDense:
    def __init__(self, docs): self.docs = docs
    def search(self, query, top_k=10, filters=None):
        return self.docs[:top_k]


def test_hybrid_fuses_dense_and_sparse():
    docs = _docs()
    hybrid = HybridRetriever(dense=_FakeDense(docs), sparse=BM25(docs))
    res = hybrid.search("quick fox", top_k=2, candidate_k=3, mode="hybrid")
    assert len(res) == 2
    ids = {r.id for r in res}
    assert ids.issubset({"1", "2", "3"})


def test_hybrid_single_backend_mode():
    docs = _docs()
    hybrid = HybridRetriever(dense=None, sparse=BM25(docs))
    res = hybrid.search("lazy dog", top_k=1, mode="sparse")
    assert res[0].id == "2"
