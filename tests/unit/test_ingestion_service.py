from pathlib import Path
from typing import Optional

from app.domain.chunking import ChunkingConfig
from app.domain.models import DocumentRecord, GraphEntity, QueryFilters, RetrievalResult
from app.services.ingestion_service import IngestionService


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text))] for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return [float(len(query))]


class FakeVectorRepository:
    def __init__(self) -> None:
        self.records: dict[str, DocumentRecord] = {}
        self.by_hash: dict[str, DocumentRecord] = {}
        self.chunks = []
        self.deleted: list[str] = []

    def upsert_chunks(self, chunks):
        self.chunks.extend(chunks)

    def delete_document(self, document_id: str):
        self.deleted.append(document_id)
        self.records.pop(document_id, None)

    def list_documents(self):
        return list(self.records.values())

    def dense_search(self, query_embedding: list[float], top_k: int, filters: Optional[QueryFilters] = None):
        return []

    def list_chunks(self, filters: Optional[QueryFilters] = None):
        return [RetrievalResult(chunk_id=chunk.chunk_id, text=chunk.text, metadata=chunk.metadata, score=0.0) for chunk in self.chunks]

    def get_document_by_hash(self, file_hash: str):
        return self.by_hash.get(file_hash)

    def upsert_document_record(self, record: DocumentRecord):
        self.records[record.document_id] = record
        self.by_hash[record.file_hash] = record


class FakeEntityExtractor:
    def extract(self, text: str):
        _ = text
        return [GraphEntity(name="Leave Policy", entity_type="Policy")]


class FakeGraphRepo:
    def __init__(self) -> None:
        self.calls = []

    def upsert_chunk_entities(self, document_id: str, chunk_id: str, entities):
        self.calls.append((document_id, chunk_id, entities))

    def get_related_facts(self, entities: list[str], limit: int = 10):
        _ = (entities, limit)
        return []

    def delete_document_entities(self, document_id: str):
        _ = document_id


def test_ingest_skips_duplicate(monkeypatch):
    repo = FakeVectorRepository()
    service = IngestionService(FakeEmbeddingProvider(), repo)

    existing = DocumentRecord(document_id="doc-1", filename="a.txt", file_hash="same-hash")
    repo.upsert_document_record(existing)

    monkeypatch.setattr("app.services.ingestion_service.file_sha256", lambda _: "same-hash")
    monkeypatch.setattr("app.services.ingestion_service.parse_file", lambda _: [(1, "hello world")])

    result = service.ingest_file(
        file_path=Path("dummy.txt"),
        source_filename="a.txt",
        department="HR",
        category="Policy",
        doc_date="2024-01-01",
        chunk_config=ChunkingConfig(strategy="fixed", chunk_size=10, overlap=2),
    )
    assert result["status"] == "skipped_duplicate"
    assert result["chunk_count"] == 0


def test_ingest_replaces_same_filename_with_new_hash(monkeypatch):
    repo = FakeVectorRepository()
    service = IngestionService(FakeEmbeddingProvider(), repo)
    old = DocumentRecord(document_id="old-doc", filename="a.txt", file_hash="old")
    repo.upsert_document_record(old)

    monkeypatch.setattr("app.services.ingestion_service.file_sha256", lambda _: "new-hash")
    monkeypatch.setattr("app.services.ingestion_service.parse_file", lambda _: [(1, "hello world from new file")])

    result = service.ingest_file(
        file_path=Path("dummy.txt"),
        source_filename="a.txt",
        department="HR",
        category="Policy",
        doc_date="2024-01-01",
        chunk_config=ChunkingConfig(strategy="fixed", chunk_size=10, overlap=2),
    )
    assert result["status"] == "ingested"
    assert "old-doc" in repo.deleted
    assert result["chunk_count"] > 0


def test_ingest_writes_graph_entities(monkeypatch):
    repo = FakeVectorRepository()
    graph_repo = FakeGraphRepo()
    service = IngestionService(
        FakeEmbeddingProvider(),
        repo,
        entity_extractor=FakeEntityExtractor(),
        graph_repository=graph_repo,
    )

    monkeypatch.setattr("app.services.ingestion_service.file_sha256", lambda _: "new-hash")
    monkeypatch.setattr("app.services.ingestion_service.parse_file", lambda _: [(1, "hello world from new file")])

    result = service.ingest_file(
        file_path=Path("dummy.txt"),
        source_filename="a.txt",
        department="HR",
        category="Policy",
        doc_date="2024-01-01",
        chunk_config=ChunkingConfig(strategy="fixed", chunk_size=10, overlap=2),
    )
    assert result["status"] == "ingested"
    assert len(graph_repo.calls) > 0
