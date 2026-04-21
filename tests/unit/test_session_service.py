from app.services.session_service import CookieSessionProvider


def test_session_provider_reuses_incoming_session():
    provider = CookieSessionProvider()
    session_id, created = provider.get_or_create_session_id("abc123")
    assert session_id == "abc123"
    assert created is False


def test_session_provider_creates_session_when_missing():
    provider = CookieSessionProvider()
    session_id, created = provider.get_or_create_session_id(None)
    assert session_id
    assert created is True
