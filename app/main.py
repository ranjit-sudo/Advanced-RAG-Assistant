from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging

settings = get_settings()
configure_logging(settings)

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])

_OPENAPI_TAGS = [
    {"name": "Ingestion", "description": "Upload documents and index chunks into the vector store."},
    {"name": "Query", "description": "Ask questions using dense, sparse, or hybrid retrieval."},
    {"name": "Documents", "description": "List or remove ingested documents."},
    {"name": "Health", "description": "Service and configuration status."},
]

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description=(
        "Advanced RAG Knowledge Assistant API. "
        "**Interactive docs (Swagger UI):** [`/docs`](/docs) — try endpoints here. "
        "Alternative UI: [`/redoc`](/redoc). OpenAPI JSON: [`/openapi.json`](/openapi.json)."
    ),
    openapi_tags=_OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)
app.include_router(router)


@app.get("/")
@limiter.limit(settings.rate_limit)
async def root(request: Request) -> JSONResponse:
    _ = request
    return JSONResponse(
        {
            "message": f"{settings.app_name} is running",
            "docs": {
                "swagger_ui": "/docs",
                "redoc": "/redoc",
                "openapi_json": "/openapi.json",
            },
        }
    )
