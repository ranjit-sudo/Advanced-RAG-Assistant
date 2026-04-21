from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings
from app.domain.interfaces import VectorRepository
from app.domain.models import Chunk, DocumentRecord, QueryFilters, RetrievalResult


class ChromaVectorRepository(VectorRepository):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(name=settings.chroma_collection_name)
        self._manifest_path = Path(settings.document_manifest_path)

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=[chunk.embedding for chunk in chunks],
        )

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})
        manifest = self._load_manifest()
        manifest.pop(document_id, None)
        self._save_manifest(manifest)

    def list_documents(self) -> list[DocumentRecord]:
        manifest = self._load_manifest()
        return [
            DocumentRecord(
                document_id=doc_id,
                filename=data["filename"],
                file_hash=data["file_hash"],
                department=data.get("department"),
                category=data.get("category"),
                doc_date=data.get("doc_date"),
                pages=data.get("pages"),
                ingested_at=data.get("ingested_at", ""),
            )
            for doc_id, data in manifest.items()
        ]

    def dense_search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: QueryFilters | None = None,
    ) -> list[RetrievalResult]:
        where = _filters_to_where(filters)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where if where else None,
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        payload: list[RetrievalResult] = []
        for idx, chunk_id in enumerate(ids):
            distance = distances[idx] if idx < len(distances) else 0.0
            payload.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    text=docs[idx],
                    metadata=metadatas[idx],
                    score=1.0 - float(distance),
                )
            )
        return payload

    def list_chunks(self, filters: QueryFilters | None = None) -> list[RetrievalResult]:
        where = _filters_to_where(filters)
        payload = self._collection.get(where=where if where else None, include=["documents", "metadatas"])
        ids = payload.get("ids", [])
        docs = payload.get("documents", [])
        metadatas = payload.get("metadatas", [])
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                text=docs[idx],
                metadata=metadatas[idx],
                score=0.0,
            )
            for idx, chunk_id in enumerate(ids)
        ]

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        manifest = self._load_manifest()
        for doc_id, data in manifest.items():
            if data.get("file_hash") == file_hash:
                return DocumentRecord(
                    document_id=doc_id,
                    filename=data["filename"],
                    file_hash=data["file_hash"],
                    department=data.get("department"),
                    category=data.get("category"),
                    doc_date=data.get("doc_date"),
                    pages=data.get("pages"),
                    ingested_at=data.get("ingested_at", ""),
                )
        return None

    def upsert_document_record(self, record: DocumentRecord) -> None:
        manifest = self._load_manifest()
        manifest[record.document_id] = {
            "filename": record.filename,
            "file_hash": record.file_hash,
            "department": record.department,
            "category": record.category,
            "doc_date": record.doc_date,
            "pages": record.pages,
            "ingested_at": record.ingested_at,
        }
        self._save_manifest(manifest)

    def _load_manifest(self) -> dict[str, Any]:
        if not self._manifest_path.exists():
            return {}
        return json.loads(self._manifest_path.read_text(encoding="utf-8") or "{}")

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self._manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _filters_to_where(filters: QueryFilters | None) -> dict[str, Any]:
    if not filters:
        return {}

    clauses: list[dict[str, Any]] = []
    if filters.department:
        clauses.append({"department": filters.department})
    if filters.category:
        clauses.append({"category": filters.category})
    if filters.source_filename:
        clauses.append({"source_filename": filters.source_filename})
    if filters.year:
        clauses.append({"doc_year": filters.year})

    if not clauses:
        return {}
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
