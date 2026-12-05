"""Cross-encoder reranker (sentence-transformers), loaded lazily.

A cross-encoder reads the query and each chunk together, so it can match
paraphrases a lexical scorer misses. The model is downloaded from Hugging Face
on first use; inject `model` (anything with `.predict(list[tuple[str, str]])`) to
avoid that, as the tests do.

score = (1 - prior_weight) * cross_encoder_score + prior_weight * retrieval_prior
with both terms min-max normalised over the candidates. prior_weight defaults
to 0 (pure cross-encoder ordering)."""
from __future__ import annotations

from app.rag.types import RetrievedChunk

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in values]


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, *, prior_weight: float = 0.0,
                 batch_size: int = 32, model=None):
        if not 0.0 <= prior_weight <= 1.0:
            raise ValueError("prior_weight must be in [0, 1]")
        self.model_name, self.prior_weight, self.batch_size = model_name, prior_weight, batch_size
        self._model = model

    def _get_model(self):  # pragma: no cover - needs the optional dependency + download
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy, optional
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._model if self._model is not None else self._get_model()
        raw = [float(s) for s in model.predict([(query, c.text) for c in candidates],
                                                batch_size=self.batch_size)]
        ce, prior = _minmax(raw), _minmax([c.score for c in candidates])
        w = self.prior_weight
        out = [RetrievedChunk(id=c.id, text=c.text, score=(1 - w) * s + w * p,
                              metadata={**c.metadata, "retrieval_score": c.score, "cross_encoder_score": r})
               for c, s, p, r in zip(candidates, ce, prior, raw)]
        out.sort(key=lambda x: x.score, reverse=True)
        return out[:top_n]
