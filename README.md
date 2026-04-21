# Advanced RAG Knowledge Assistant (Phase 2)

This repository contains a modular, testable implementation of:
- Document ingestion (PDF/DOCX/TXT/CSV)
- Embedding + persistent vector storage
- Hybrid retrieval (dense + BM25 + RRF + rerank)
- Graph contextual reasoning (Neo4j)
- Conversation memory with Redis and cookie sessions
- Metadata filtering
- Async FastAPI endpoints

## 1) Setup

1. Create virtual environment and install dependencies:
   - `python -m venv .venv`
   - `source .venv/bin/activate`
   - `pip install -r requirements.txt`
2. Copy env template:
   - `cp .env.example .env`
3. Fill Azure OpenAI values in `.env`:
   - `AZURE_OPENAI_EMBEDDING_API_KEY`
   - `AZURE_OPENAI_EMBEDDING_ENDPOINT`
   - `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`
   - `AZURE_OPENAI_CHAT_API_KEY`
   - `AZURE_OPENAI_CHAT_ENDPOINT`
   - `AZURE_OPENAI_CHAT_DEPLOYMENT`
   - `AZURE_OPENAI_API_VERSION`

## 2) Run API

- `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`

**Swagger UI (interactive API testing):** open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser. ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc). Raw schema: `/openapi.json`.

### Phase 2 services (Neo4j + Redis)

- `docker compose up -d`
- Neo4j UI: `http://localhost:7474`
- Redis: `localhost:6379`

Endpoints:
- `POST /ingest`
- `POST /query`
- `GET /documents`
- `DELETE /document/{id}`
- `GET /health`

## 3) Tests

- `pytest -q`

## 4) Quick Validation Checklist (Phase 2)

Use this to verify end-to-end behavior in about 10 minutes.

1. Start infra and API
   - `docker compose up -d`
   - `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`
2. Open Swagger
   - [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
3. Health check
   - Run `GET /health`
   - Expect `status: ok` (or `degraded` with missing env keys listed clearly)
4. Ingest one sample file
   - Run `POST /ingest` with a small `.txt`/`.pdf`
   - Expect `status: ingested` and `chunk_count > 0`
5. First query (creates session cookie)
   - Run `POST /query` with:
     - `mode: hybrid`
     - `include_debug_context: true`
   - Expect:
     - `answer` with `sources`
     - non-empty `session_id`
     - optional `graph_context` and `memory_context` fields
6. Follow-up query (memory continuity)
   - Run another related `POST /query` in same Swagger session
   - Expect:
     - same `session_id`
     - response reflects prior turn context
7. Documents listing
   - Run `GET /documents`
   - Expect ingested file metadata present
8. Deletion cleanup
   - Run `DELETE /document/{document_id}` using ID from ingest/list
   - Expect delete success, then confirm with `GET /documents` that record is gone

## Design notes

- Domain logic is isolated in `app/domain`.
- External dependencies live in `app/adapters`.
- Services orchestrate workflows in `app/services`.
- API handlers in `app/api` stay thin and validate I/O only.

This design allows each module to be unit-tested independently and swapped later (for example, Chroma -> Pinecone).
