from fastapi.testclient import TestClient
from typing import Optional

from app.core.dependencies import get_ingestion_service, get_query_service, get_vector_repository
from app.domain.models import DocumentRecord, GraphFact, MemoryTurn, RetrievalResult
from app.main import app


class FakeIngestionService:
    def ingest_file(self, **kwargs):
        return {"document_id": "doc-123", "status": "ingested", "chunk_count": 2}


class FakeQueryService:
    def answer_query(self, query: str, top_k: int, mode: str, filters, session_id: Optional[str] = None):
        _ = (query, top_k, mode, filters, session_id)
        return (
            "Leave policy allows 20 paid leaves.",
            [
                RetrievalResult(
                    chunk_id="doc-123:1",
                    text="Leave policy allows 20 paid leaves each year.",
                    metadata={"source_filename": "hr_policy.txt", "page_number": 1},
                    score=0.9,
                )
            ],
            [GraphFact(source_entity="Leave Policy", relation="RELATED_TO", target_entity="HR Department", weight=2)],
            [MemoryTurn(role="user", content="What is leave policy?")],
        )


class FakeVectorRepo:
    def list_documents(self):
        return [
            DocumentRecord(
                document_id="doc-123",
                filename="hr_policy.txt",
                file_hash="hash",
                department="HR",
                category="Policy",
                doc_date="2024-01-01",
                pages=5,
                ingested_at="2026-01-01T00:00:00",
            )
        ]

    def delete_document(self, document_id: str):
        _ = document_id


def test_query_endpoint_returns_answer_with_sources():
    app.dependency_overrides[get_query_service] = lambda: FakeQueryService()
    client = TestClient(app)
    response = client.post(
        "/query",
        json={
            "query": "What is leave policy?",
            "mode": "hybrid",
            "top_k": 3,
            "filters": {"department": "HR", "year": 2024},
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "answer" in payload
    assert payload["sources"][0]["source_filename"] == "hr_policy.txt"
    assert "session_id" in payload
    app.dependency_overrides.clear()


def test_query_endpoint_sets_session_cookie():
    app.dependency_overrides[get_query_service] = lambda: FakeQueryService()
    client = TestClient(app)
    response = client.post(
        "/query",
        json={
            "query": "What is leave policy?",
            "mode": "hybrid",
            "top_k": 3,
        },
    )
    assert response.status_code == 200
    assert "set-cookie" in response.headers
    app.dependency_overrides.clear()


def test_documents_endpoint_lists_records():
    app.dependency_overrides[get_vector_repository] = lambda: FakeVectorRepo()
    client = TestClient(app)
    response = client.get("/documents")
    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["filename"] == "hr_policy.txt"
    app.dependency_overrides.clear()


def test_ingest_endpoint_accepts_supported_file():
    app.dependency_overrides[get_ingestion_service] = lambda: FakeIngestionService()
    client = TestClient(app)
    response = client.post(
        "/ingest",
        files={"file": ("sample.txt", b"Company leave policy", "text/plain")},
        data={"department": "HR", "category": "Policy", "doc_date": "2024-01-01"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ingested"
    app.dependency_overrides.clear()
