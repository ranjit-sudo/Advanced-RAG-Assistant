from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile

from app.api.schemas import (
    DocumentItem,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceItem,
)
from app.core.config import get_settings
from app.core.dependencies import (
    get_graph_repository,
    get_ingestion_service,
    get_query_service,
    get_session_provider,
    get_vector_repository,
)
from app.domain.chunking import ChunkingConfig
from app.domain.interfaces import GraphRepository, SessionProvider, VectorRepository
from app.domain.models import QueryFilters
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService

router = APIRouter()

ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt", ".csv"}


@router.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    department: str | None = Form(default=None),
    category: str | None = Form(default=None),
    doc_date: str | None = Form(default=None),
    strategy: str = Form(default="fixed"),
    chunk_size: int = Form(default=512),
    overlap: int = Form(default=50),
    semantic_similarity_threshold: float = Form(default=0.45),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    _ = request
    uploaded_name = file.filename or "uploaded_file"
    suffix = Path(uploaded_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large; max size is 20MB")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = ingestion_service.ingest_file(
            file_path=tmp_path,
            source_filename=uploaded_name,
            department=department,
            category=category,
            doc_date=doc_date,
            chunk_config=ChunkingConfig(
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
                semantic_similarity_threshold=semantic_similarity_threshold,
            ),
        )
        return IngestResponse(**result)
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_documents(
    request: Request,
    response: Response,
    payload: QueryRequest,
    query_service: QueryService = Depends(get_query_service),
    session_provider: SessionProvider = Depends(get_session_provider),
) -> QueryResponse:
    _ = request
    settings = get_settings()
    top_k = min(payload.top_k, settings.max_top_k)
    filters = QueryFilters(**(payload.filters.model_dump() if payload.filters else {}))
    incoming_session_id = request.cookies.get(settings.session_cookie_name)
    session_id, is_new_session = session_provider.get_or_create_session_id(incoming_session_id)

    answer, results, graph_facts, memory_turns = query_service.answer_query(
        query=payload.query,
        top_k=top_k,
        mode=payload.mode,
        filters=filters,
        session_id=session_id,
    )
    if is_new_session:
        response.set_cookie(
            key=settings.session_cookie_name,
            value=session_id,
            max_age=settings.session_cookie_max_age,
            httponly=settings.session_cookie_httponly,
            secure=settings.session_cookie_secure,
            samesite=settings.session_cookie_samesite,
        )

    sources = [
        SourceItem(
            chunk_id=item.chunk_id,
            source_filename=item.metadata.get("source_filename"),
            page_number=item.metadata.get("page_number"),
            score=item.score,
            excerpt=item.text[:300],
        )
        for item in results
    ]
    debug_graph_context = None
    debug_memory_context = None
    if payload.include_debug_context:
        debug_graph_context = [
            f"{fact.source_entity} -[{fact.relation}]-> {fact.target_entity} ({fact.weight})"
            for fact in graph_facts
        ]
        debug_memory_context = [f"{turn.role}: {turn.content}" for turn in memory_turns]
    return QueryResponse(
        answer=answer,
        mode=payload.mode,
        sources=sources,
        session_id=session_id,
        graph_context=debug_graph_context,
        memory_context=debug_memory_context,
    )


@router.get("/documents", response_model=list[DocumentItem], tags=["Documents"])
async def list_documents(
    request: Request,
    vector_repository: VectorRepository = Depends(get_vector_repository),
) -> list[DocumentItem]:
    _ = request
    records = vector_repository.list_documents()
    return [DocumentItem(**record.__dict__) for record in records]


@router.delete("/document/{document_id}", tags=["Documents"])
async def delete_document(
    document_id: str,
    request: Request,
    vector_repository: VectorRepository = Depends(get_vector_repository),
    graph_repository: GraphRepository = Depends(get_graph_repository),
) -> dict[str, str]:
    _ = request
    vector_repository.delete_document(document_id)
    graph_repository.delete_document_entities(document_id)
    return {"status": "deleted", "document_id": document_id}


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    _ = request
    settings = get_settings()
    missing = settings.validate_azure_config()
    return HealthResponse(
        status="ok" if not missing else "degraded",
        app_name=settings.app_name,
        missing_config=missing,
    )
