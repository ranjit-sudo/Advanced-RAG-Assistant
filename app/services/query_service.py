from __future__ import annotations

from app.domain.interfaces import (
    ChatProvider,
    ConversationMemoryStore,
    EmbeddingProvider,
    EntityExtractor,
    GraphRepository,
    Reranker,
    VectorRepository,
)
from app.domain.models import GraphFact, MemoryTurn, QueryFilters, RetrievalResult
from app.domain.retrieval import BM25Retriever, RRFusion


class QueryService:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        reranker: Reranker,
        chat_provider: ChatProvider,
        rrf_k: int = 60,
        graph_repository: GraphRepository | None = None,
        entity_extractor: EntityExtractor | None = None,
        memory_store: ConversationMemoryStore | None = None,
        memory_window_size: int = 5,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.reranker = reranker
        self.chat_provider = chat_provider
        self.fusion = RRFusion(k=rrf_k)
        self.graph_repository = graph_repository
        self.entity_extractor = entity_extractor
        self.memory_store = memory_store
        self.memory_window_size = memory_window_size

    def dense_retrieve(self, query: str, top_k: int, filters: QueryFilters | None = None) -> list[RetrievalResult]:
        query_embedding = self.embedding_provider.embed_query(query)
        return self.vector_repository.dense_search(query_embedding, top_k, filters)

    def sparse_retrieve(self, query: str, top_k: int, filters: QueryFilters | None = None) -> list[RetrievalResult]:
        corpus = self.vector_repository.list_chunks(filters=filters)
        retriever = BM25Retriever(corpus)
        return retriever.search(query=query, top_k=top_k)

    def hybrid_retrieve(self, query: str, top_k: int, filters: QueryFilters | None = None) -> list[RetrievalResult]:
        dense_results = self.dense_retrieve(query=query, top_k=top_k, filters=filters)
        sparse_results = self.sparse_retrieve(query=query, top_k=top_k, filters=filters)
        fused = self.fusion.combine([dense_results, sparse_results], top_k=max(top_k * 2, top_k))
        return self.reranker.rerank(query=query, candidates=fused, top_k=top_k)

    def answer_query(
        self,
        query: str,
        top_k: int,
        mode: str = "hybrid",
        filters: QueryFilters | None = None,
        session_id: str | None = None,
    ) -> tuple[str, list[RetrievalResult], list[GraphFact], list[MemoryTurn]]:
        if mode == "dense":
            results = self.dense_retrieve(query, top_k, filters)
        elif mode == "sparse":
            results = self.sparse_retrieve(query, top_k, filters)
        else:
            results = self.hybrid_retrieve(query, top_k, filters)

        graph_facts = self._fetch_graph_facts(results)
        memory_turns = self._fetch_memory(session_id=session_id)
        answer = self.chat_provider.answer_with_context(
            query=query,
            context_chunks=results,
            graph_facts=graph_facts,
            memory_turns=memory_turns,
        )
        self._persist_memory(session_id=session_id, query=query, answer=answer)
        return answer, results, graph_facts, memory_turns

    def _fetch_graph_facts(self, retrieval_results: list[RetrievalResult]) -> list[GraphFact]:
        if not self.graph_repository or not self.entity_extractor:
            return []
        entity_names: list[str] = []
        seen = set()
        for item in retrieval_results:
            for entity in self.entity_extractor.extract(item.text):
                normalized = entity.name.lower()
                if normalized in seen:
                    continue
                seen.add(normalized)
                entity_names.append(entity.name)
                if len(entity_names) >= 10:
                    break
            if len(entity_names) >= 10:
                break
        return self.graph_repository.get_related_facts(entity_names, limit=10)

    def _fetch_memory(self, session_id: str | None) -> list[MemoryTurn]:
        if not session_id or not self.memory_store:
            return []
        return self.memory_store.get_recent_turns(session_id=session_id, limit=self.memory_window_size)

    def _persist_memory(self, session_id: str | None, query: str, answer: str) -> None:
        if not session_id or not self.memory_store:
            return
        self.memory_store.append_turn(session_id, MemoryTurn(role="user", content=query))
        self.memory_store.append_turn(session_id, MemoryTurn(role="assistant", content=answer))
