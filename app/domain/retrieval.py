from __future__ import annotations

from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.domain.models import QueryFilters, RetrievalResult


class BM25Retriever:
    def __init__(self, corpus: list[RetrievalResult]) -> None:
        self.corpus = corpus
        tokenized = [item.text.lower().split() for item in corpus]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, top_k: int) -> list[RetrievalResult]:
        if not self._bm25 or not self.corpus:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            item = self.corpus[idx]
            results.append(
                RetrievalResult(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    metadata=item.metadata,
                    score=float(score),
                )
            )
        return results


class RRFusion:
    def __init__(self, k: int = 60) -> None:
        self.k = k

    def combine(self, ranked_lists: list[list[RetrievalResult]], top_k: int) -> list[RetrievalResult]:
        fused_scores: dict[str, float] = defaultdict(float)
        first_seen: dict[str, RetrievalResult] = {}

        for ranked in ranked_lists:
            for rank, item in enumerate(ranked, start=1):
                fused_scores[item.chunk_id] += 1 / (self.k + rank)
                first_seen.setdefault(item.chunk_id, item)

        merged = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                text=first_seen[chunk_id].text,
                metadata=first_seen[chunk_id].metadata,
                score=score,
            )
            for chunk_id, score in merged
        ]


def apply_metadata_filters(items: list[RetrievalResult], filters: QueryFilters | None) -> list[RetrievalResult]:
    if not filters:
        return items

    def include(item: RetrievalResult) -> bool:
        md = item.metadata
        if filters.department and md.get("department") != filters.department:
            return False
        if filters.category and md.get("category") != filters.category:
            return False
        if filters.source_filename and md.get("source_filename") != filters.source_filename:
            return False
        if filters.year:
            doc_date = str(md.get("doc_date", ""))
            if not doc_date.startswith(str(filters.year)):
                return False
        return True

    return [item for item in items if include(item)]
