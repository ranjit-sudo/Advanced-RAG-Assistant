from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FiltersPayload(BaseModel):
    department: str | None = None
    category: str | None = None
    year: int | None = None
    source_filename: str | None = None


class ChunkingPayload(BaseModel):
    strategy: Literal["fixed", "sentence", "semantic"] = "fixed"
    chunk_size: int = 512
    overlap: int = 50
    semantic_similarity_threshold: float = 0.45

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("chunk_size must be greater than 0")
        return value

    @field_validator("overlap")
    @classmethod
    def validate_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("overlap must be >= 0")
        return value


class IngestResponse(BaseModel):
    document_id: str
    status: str
    chunk_count: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    filters: FiltersPayload | None = None
    include_debug_context: bool = False


class SourceItem(BaseModel):
    chunk_id: str
    source_filename: str | None = None
    page_number: int | None = None
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    mode: str
    sources: list[SourceItem]
    session_id: str | None = None
    graph_context: list[str] | None = None
    memory_context: list[str] | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    missing_config: list[str]


class DocumentItem(BaseModel):
    document_id: str
    filename: str
    file_hash: str
    department: str | None = None
    category: str | None = None
    doc_date: str | None = None
    pages: int | None = None
    ingested_at: str
