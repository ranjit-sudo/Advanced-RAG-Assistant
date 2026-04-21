# API End-to-End Flow (Phase 2)

This document reflects the current implementation including:
- Hybrid retrieval from Chroma
- Graph enrichment with Neo4j
- Conversation memory with Redis
- Server-generated cookie sessions
- Optional debug context in `/query`

## 1) Runtime Wiring

App startup (`app/main.py`):
1. Load settings from `.env`
2. Configure logging
3. Configure global rate limit middleware (`slowapi`)
4. Register routes + Swagger

Dependency wiring (`app/core/dependencies.py`):
- `get_vector_repository()` -> `ChromaVectorRepository`
- `get_embedding_provider()` -> `AzureOpenAIEmbeddingProvider`
- `get_chat_provider()` -> `AzureOpenAIChatProvider`
- `get_reranker()` -> `CrossEncoderReranker`
- `get_entity_extractor()` -> `RegexEntityExtractor`
- `get_graph_repository()` -> `Neo4jGraphRepository` or `NoopGraphRepository` fallback
- `get_memory_store()` -> `RedisConversationMemoryStore` or `InMemoryConversationMemoryStore` fallback
- `get_session_provider()` -> `CookieSessionProvider`
- `get_ingestion_service()` / `get_query_service()` compose these pieces

All providers are cached (`lru_cache`), so objects are reused across requests.

---

## 2) `POST /ingest`

### Request
`multipart/form-data`:
- required: `file`
- optional: `department`, `category`, `doc_date`
- chunk controls: `strategy`, `chunk_size`, `overlap`, `semantic_similarity_threshold`

### Call sequence
1. `routes.ingest_document(...)`
2. Validate extension and size (20MB max)
3. Save upload to temp file
4. `IngestionService.ingest_file(...)`
5. In service:
   - Compute `sha256` hash
   - Check duplicate by hash (`vector_repository.get_document_by_hash`)
   - If same filename exists but different hash -> delete old document chunks
   - Parse file (`parse_file`)
   - Clean text (`strip_common_artifacts`)
   - Chunk text (`ChunkingStrategy`)
   - Embed chunks (`AzureOpenAIEmbeddingProvider.embed_texts`)
   - Upsert chunks into Chroma (`upsert_chunks`)
   - Extract entities per chunk (`RegexEntityExtractor.extract`)
   - Upsert entities + relations in Neo4j (`Neo4jGraphRepository.upsert_chunk_entities`)
   - Upsert document record in manifest JSON (`upsert_document_record`)
6. Route returns `IngestResponse`
7. Temp file is deleted in `finally`

### Data mutations
- Temporary file: create + delete
- Chroma: chunk upsert
- Neo4j: document/chunk/entity nodes + relations upsert
- Manifest JSON: document metadata upsert

---

## 3) `POST /query`

### Request
JSON payload:
- `query`
- `mode` (`dense` / `sparse` / `hybrid`)
- `top_k`
- optional `filters`
- optional `include_debug_context` (default `false`)

### Session behavior
- Route reads session cookie `SESSION_COOKIE_NAME`
- `CookieSessionProvider.get_or_create_session_id(...)`
  - if cookie missing -> generate new UUID
  - route sets `Set-Cookie` with configured max age, security, samesite, httponly

### Core retrieval + answer flow
1. `routes.query_documents(...)`
2. Normalize `top_k` to `MAX_TOP_K`
3. Build `QueryFilters`
4. `QueryService.answer_query(query, top_k, mode, filters, session_id)`
5. Inside service:
   - retrieval branch:
     - dense: embed query -> Chroma `dense_search`
     - sparse: Chroma `list_chunks` -> BM25
     - hybrid: dense + sparse -> RRF fusion -> reranker
   - graph enrichment:
     - extract entities from top retrieval chunks
     - fetch related facts from Neo4j (`get_related_facts`)
   - memory enrichment:
     - fetch recent turns from Redis (`get_recent_turns`, sliding window)
   - answer generation:
     - `AzureOpenAIChatProvider.answer_with_context(...)`
     - prompt includes retrieved chunks + graph facts + memory turns
   - memory write:
     - append user turn
     - append assistant turn
     - Redis TTL refreshed
6. Route maps `RetrievalResult -> SourceItem`
7. Route returns `QueryResponse` with:
   - `answer`, `mode`, `sources`, `session_id`
   - optional `graph_context` + `memory_context` when `include_debug_context=true`

### Data mutations
- Chroma: read only
- Neo4j: read only (during query)
- Redis: read + append + trim + TTL refresh
- Cookie: created on first query

---

## 4) `GET /documents`

### Flow
1. `routes.list_documents(...)`
2. `vector_repository.list_documents()`
3. repository reads manifest JSON and maps to `DocumentRecord`
4. route returns `DocumentItem[]`

### Data mutations
- none (read-only)

---

## 5) `DELETE /document/{document_id}`

### Flow
1. `routes.delete_document(...)`
2. `vector_repository.delete_document(document_id)`
   - delete chunks from Chroma
   - remove manifest entry
3. `graph_repository.delete_document_entities(document_id)`
   - remove graph chunk links/entity mentions tied to document chunk path
4. return delete status

### Data mutations
- Chroma: delete by `document_id`
- Manifest JSON: remove key
- Neo4j: delete document/chunk subtree relationships

---

## 6) `GET /health`

### Flow
1. `routes.health_check(...)`
2. `settings.validate_azure_config()`
3. return:
   - `status=ok` when complete
   - `status=degraded` with missing keys list otherwise

### Data mutations
- none

---

## 7) `GET /`

Returns:
- service message
- docs links (`/docs`, `/redoc`, `/openapi.json`)

---

## 8) Storage Map

### Chroma (vector store)
Chunk-level entries:
- `id`: `{document_id}:{chunk_index}`
- `document`: cleaned chunk text
- `embedding`: vector
- metadata:
  - `document_id`, `source_filename`, `page_number`
  - `department`, `category`, `doc_date`, `doc_year`
  - `chunk_index`

### Manifest JSON (`DOCUMENT_MANIFEST_PATH`)
Document-level fields:
- `filename`, `file_hash`, `department`, `category`, `doc_date`, `pages`, `ingested_at`

### Neo4j
Graph nodes and relations:
- `Document`, `Chunk`, `Entity`
- `(:Document)-[:HAS_CHUNK]->(:Chunk)`
- `(:Chunk)-[:MENTIONS]->(:Entity)`
- `(:Entity)-[:RELATED_TO]-(:Entity)` with weight

### Redis
Per-session key:
- `session:{session_id}:turns`
- stores list of serialized `MemoryTurn`
- list trimmed to `MEMORY_WINDOW_SIZE`
- key TTL = `MEMORY_TTL_SECONDS`

---

## 9) Mermaid Sequence (Phase 2 Query)

```mermaid
sequenceDiagram
  participant Client
  participant API as QueryRoute
  participant Session as SessionProvider
  participant QuerySvc as QueryService
  participant Vector as ChromaRepo
  participant Graph as Neo4jRepo
  participant Memory as RedisMemory
  participant LLM as AzureChat

  Client->>API: POST /query
  API->>Session: get_or_create_session_id(cookie)
  Session-->>API: session_id, is_new
  API->>QuerySvc: answer_query(..., session_id)
  QuerySvc->>Vector: retrieve (dense/sparse/hybrid)
  Vector-->>QuerySvc: retrieval_results
  QuerySvc->>Graph: get_related_facts(entities)
  Graph-->>QuerySvc: graph_facts
  QuerySvc->>Memory: get_recent_turns(session_id)
  Memory-->>QuerySvc: memory_turns
  QuerySvc->>LLM: answer_with_context(retrieval, graph, memory)
  LLM-->>QuerySvc: answer
  QuerySvc->>Memory: append user turn
  QuerySvc->>Memory: append assistant turn
  QuerySvc-->>API: answer + sources + graph/memory context
  API-->>Client: QueryResponse (+ Set-Cookie if new)
```
