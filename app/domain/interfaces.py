from __future__ import annotations

from typing import Protocol

from app.domain.models import (
    Chunk,
    DocumentRecord,
    GraphEntity,
    GraphFact,
    MemoryTurn,
    QueryFilters,
    RetrievalResult,
)


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class ChatProvider(Protocol):
    def answer_with_context(
        self,
        query: str,
        context_chunks: list[RetrievalResult],
        graph_facts: list[GraphFact] | None = None,
        memory_turns: list[MemoryTurn] | None = None,
    ) -> str:
        ...


class VectorRepository(Protocol):
    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        ...

    def delete_document(self, document_id: str) -> None:
        ...

    def list_documents(self) -> list[DocumentRecord]:
        ...

    def dense_search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: QueryFilters | None = None,
    ) -> list[RetrievalResult]:
        ...

    def list_chunks(self, filters: QueryFilters | None = None) -> list[RetrievalResult]:
        ...

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        ...

    def upsert_document_record(self, record: DocumentRecord) -> None:
        ...


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        ...


class EntityExtractor(Protocol):
    def extract(self, text: str) -> list[GraphEntity]:
        ...


class GraphRepository(Protocol):
    def upsert_chunk_entities(
        self,
        document_id: str,
        chunk_id: str,
        entities: list[GraphEntity],
    ) -> None:
        ...

    def get_related_facts(self, entities: list[str], limit: int = 10) -> list[GraphFact]:
        ...

    def delete_document_entities(self, document_id: str) -> None:
        ...


class ConversationMemoryStore(Protocol):
    def get_recent_turns(self, session_id: str, limit: int) -> list[MemoryTurn]:
        ...

    def append_turn(self, session_id: str, turn: MemoryTurn) -> None:
        ...


class SessionProvider(Protocol):
    def get_or_create_session_id(self, incoming_session_id: str | None) -> tuple[str, bool]:
        ...
