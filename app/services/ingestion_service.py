from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from app.adapters.file_parsers import parse_file
from app.domain.chunking import ChunkingConfig, ChunkingStrategy
from app.domain.cleaning import strip_common_artifacts
from app.domain.interfaces import EmbeddingProvider, EntityExtractor, GraphRepository, VectorRepository
from app.domain.models import Chunk, DocumentRecord
from app.services.hash_service import file_sha256


class IngestionService:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        chunking_strategy: ChunkingStrategy | None = None,
        entity_extractor: EntityExtractor | None = None,
        graph_repository: GraphRepository | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.chunking_strategy = chunking_strategy or ChunkingStrategy()
        self.entity_extractor = entity_extractor
        self.graph_repository = graph_repository

    def ingest_file(
        self,
        file_path: Path,
        source_filename: str,
        department: str | None,
        category: str | None,
        doc_date: str | None,
        chunk_config: ChunkingConfig,
    ) -> dict[str, str | int]:
        file_hash = file_sha256(file_path)
        existing = self.vector_repository.get_document_by_hash(file_hash)
        if existing:
            return {
                "document_id": existing.document_id,
                "status": "skipped_duplicate",
                "chunk_count": 0,
            }

        # Upsert semantics: if same file name is re-uploaded with new content,
        # replace older indexed chunks for that logical document.
        for record in self.vector_repository.list_documents():
            if record.filename == source_filename:
                self.vector_repository.delete_document(record.document_id)

        document_id = str(uuid4())
        parsed_pages = parse_file(file_path)
        chunks = self._build_chunks(
            document_id=document_id,
            file_path=file_path,
            source_filename=source_filename,
            pages=parsed_pages,
            department=department,
            category=category,
            doc_date=doc_date,
            chunk_config=chunk_config,
        )
        embeddings = self.embedding_provider.embed_texts([chunk.text for chunk in chunks])
        for idx, emb in enumerate(embeddings):
            chunks[idx].embedding = emb
        self.vector_repository.upsert_chunks(chunks)

        if self.entity_extractor and self.graph_repository:
            for chunk in chunks:
                entities = self.entity_extractor.extract(chunk.text)
                self.graph_repository.upsert_chunk_entities(
                    document_id=document_id,
                    chunk_id=chunk.chunk_id,
                    entities=entities,
                )

        record = DocumentRecord(
            document_id=document_id,
            filename=source_filename,
            file_hash=file_hash,
            department=department,
            category=category,
            doc_date=doc_date,
            pages=len(parsed_pages),
        )
        self.vector_repository.upsert_document_record(record)
        return {
            "document_id": document_id,
            "status": "ingested",
            "chunk_count": len(chunks),
        }

    def _build_chunks(
        self,
        document_id: str,
        file_path: Path,
        source_filename: str,
        pages: list[tuple[int, str]],
        department: str | None,
        category: str | None,
        doc_date: str | None,
        chunk_config: ChunkingConfig,
    ) -> list[Chunk]:
        payload: list[Chunk] = []
        chunk_counter = 0
        doc_year = None
        if doc_date and len(doc_date) >= 4 and doc_date[:4].isdigit():
            doc_year = int(doc_date[:4])

        for page_num, text in pages:
            cleaned_text = strip_common_artifacts(text)
            for piece in self.chunking_strategy.split(cleaned_text, chunk_config):
                chunk_counter += 1
                payload.append(
                    Chunk(
                        chunk_id=f"{document_id}:{chunk_counter}",
                        text=piece,
                        metadata={
                            "document_id": document_id,
                            "source_filename": source_filename,
                            "page_number": page_num,
                            "department": department,
                            "category": category,
                            "doc_date": doc_date,
                            "doc_year": doc_year,
                            "chunk_index": chunk_counter,
                        },
                    )
                )
        return payload
