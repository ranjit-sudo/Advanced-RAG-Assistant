from __future__ import annotations

from app.domain.interfaces import Reranker
from app.domain.models import RetrievalResult


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model = None
        self._fallback = False
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name)
        except Exception:
            # Fallback keeps app functional in constrained environments.
            self._fallback = True

    def rerank(self, query: str, candidates: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        if not candidates:
            return []

        if self._model is None or self._fallback:
            query_tokens = set(query.lower().split())
            scored = []
            for item in candidates:
                overlap = len(query_tokens & set(item.text.lower().split()))
                scored.append(
                    RetrievalResult(
                        chunk_id=item.chunk_id,
                        text=item.text,
                        metadata=item.metadata,
                        score=float(overlap),
                    )
                )
            return sorted(scored, key=lambda x: x.score, reverse=True)[:top_k]

        pairs = [[query, item.text] for item in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(
            (
                RetrievalResult(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    metadata=item.metadata,
                    score=float(scores[idx]),
                )
                for idx, item in enumerate(candidates)
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        return ranked[:top_k]
