from __future__ import annotations

from app.domain.interfaces import ConversationMemoryStore, GraphRepository
from app.domain.models import GraphEntity, GraphFact, MemoryTurn


class NoopGraphRepository(GraphRepository):
    def upsert_chunk_entities(
        self,
        document_id: str,
        chunk_id: str,
        entities: list[GraphEntity],
    ) -> None:
        _ = (document_id, chunk_id, entities)

    def get_related_facts(self, entities: list[str], limit: int = 10) -> list[GraphFact]:
        _ = (entities, limit)
        return []

    def delete_document_entities(self, document_id: str) -> None:
        _ = document_id


class InMemoryConversationMemoryStore(ConversationMemoryStore):
    def __init__(self, window_size: int = 5) -> None:
        self._window_size = window_size
        self._store: dict[str, list[MemoryTurn]] = {}

    def get_recent_turns(self, session_id: str, limit: int) -> list[MemoryTurn]:
        return self._store.get(session_id, [])[:limit]

    def append_turn(self, session_id: str, turn: MemoryTurn) -> None:
        turns = self._store.setdefault(session_id, [])
        turns.insert(0, turn)
        del turns[self._window_size :]
