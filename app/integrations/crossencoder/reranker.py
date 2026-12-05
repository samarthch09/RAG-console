"""Cross-encoder reranker (sentence-transformers), loaded lazily.

A cross-encoder reads the query and each chunk together, so it can match
paraphrases a lexical scorer misses. The model is downloaded from Hugging Face
on first use; inject `model` (anything with `.predict(list[tuple[str, str]])`) to
avoid that, as the tests do.

score = (1 - prior_weight) * cross_encoder_score + prior_weight * retrieval_prior
with both terms min-max normalised over the candidates. prior_weight defaults
to 0 (pure cross-encoder ordering).

`device` defaults to "cpu": the MiniLM model is small enough that CPU is fast, and
torch's Apple-GPU (MPS) backend crashed natively on macOS 14 with torch 2.15. Pass
"cuda" or "mps" explicitly where they are known to work."""
from __future__ import annotations

import math

from app.rag.types import RetrievedChunk

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def realign_parameters(module, alignment: int = 64) -> int:
    """Copy any parameter or buffer whose memory is not `alignment`-byte aligned into
    fresh (aligned) storage. Returns how many tensors were copied.

    Why: weights memory-mapped from a safetensors file can start at an odd offset.
    With torch 2.15 on macOS 14 the CPU matmul then returns NaN for every input
    (observed with ms-marco-MiniLM-L-6-v2: data_ptr() % 64 == 2). A copy is aligned
    and computes correctly. Costs one copy of the weights (about 90 MB here)."""
    import torch  # lazy

    fixed = 0
    with torch.no_grad():
        for tensor in list(module.parameters()) + list(module.buffers()):
            if tensor.data_ptr() % alignment:
                tensor.data = tensor.data.clone()
                fixed += 1
    return fixed


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in values]


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, *, prior_weight: float = 0.0,
                 batch_size: int = 32, device: str | None = "cpu", model=None):
        if not 0.0 <= prior_weight <= 1.0:
            raise ValueError("prior_weight must be in [0, 1]")
        self.model_name, self.prior_weight, self.batch_size = model_name, prior_weight, batch_size
        self.device = device
        self._model = model

    def warmup(self) -> None:  # pragma: no cover - needs the optional dependency + download
        """Load (and on first use download) the model now, not on the first request."""
        self._get_model()

    def _get_model(self):  # pragma: no cover - needs the optional dependency + download
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy, optional
            self._model = CrossEncoder(self.model_name, device=self.device)
            realign_parameters(self._model.model)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._model if self._model is not None else self._get_model()
        raw = [float(s) for s in model.predict([(query, c.text) for c in candidates],
                                                batch_size=self.batch_size)]
        if not all(math.isfinite(r) for r in raw):
            # NaN compares false with everything, so sorting would silently keep the
            # incoming order and the reranker would look like a harmless no-op.
            raise ValueError(f"cross-encoder {self.model_name!r} returned non-finite scores")
        ce, prior = _minmax(raw), _minmax([c.score for c in candidates])
        w = self.prior_weight
        out = [RetrievedChunk(id=c.id, text=c.text, score=(1 - w) * s + w * p,
                              metadata={**c.metadata, "retrieval_score": c.score, "cross_encoder_score": r})
               for c, s, p, r in zip(candidates, ce, prior, raw)]
        out.sort(key=lambda x: x.score, reverse=True)
        return out[:top_n]
