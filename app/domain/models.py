from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    embedding: list[float] | None = None


@dataclass
class DocumentRecord:
    document_id: str
    filename: str
    file_hash: str
    department: str | None = None
    category: str | None = None
    doc_date: str | None = None
    pages: int | None = None
    ingested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


@dataclass
class QueryFilters:
    department: str | None = None
    category: str | None = None
    year: int | None = None
    source_filename: str | None = None


@dataclass
class GraphEntity:
    name: str
    entity_type: str
    confidence: float = 1.0


@dataclass
class GraphFact:
    source_entity: str
    relation: str
    target_entity: str
    weight: float = 1.0


@dataclass
class MemoryTurn:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
