from __future__ import annotations

import json

import redis

from app.core.config import Settings
from app.domain.interfaces import ConversationMemoryStore
from app.domain.models import MemoryTurn


class RedisConversationMemoryStore(ConversationMemoryStore):
    def __init__(self, settings: Settings) -> None:
        self._client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self._window_size = settings.memory_window_size
        self._ttl_seconds = settings.memory_ttl_seconds

    def get_recent_turns(self, session_id: str, limit: int) -> list[MemoryTurn]:
        key = self._key(session_id)
        rows = self._client.lrange(key, 0, max(limit, 0) - 1)
        turns: list[MemoryTurn] = []
        for row in rows:
            payload = json.loads(row)
            turns.append(
                MemoryTurn(
                    role=payload["role"],
                    content=payload["content"],
                    timestamp=payload["timestamp"],
                )
            )
        return turns

    def append_turn(self, session_id: str, turn: MemoryTurn) -> None:
        key = self._key(session_id)
        self._client.lpush(
            key,
            json.dumps(
                {
                    "role": turn.role,
                    "content": turn.content,
                    "timestamp": turn.timestamp,
                }
            ),
        )
        self._client.ltrim(key, 0, self._window_size - 1)
        self._client.expire(key, self._ttl_seconds)

    def _key(self, session_id: str) -> str:
        return f"session:{session_id}:turns"
