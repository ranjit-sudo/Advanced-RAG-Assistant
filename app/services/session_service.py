from __future__ import annotations

from uuid import uuid4

from app.domain.interfaces import SessionProvider


class CookieSessionProvider(SessionProvider):
    def get_or_create_session_id(self, incoming_session_id: str | None) -> tuple[str, bool]:
        if incoming_session_id and incoming_session_id.strip():
            return incoming_session_id.strip(), False
        return str(uuid4()), True
