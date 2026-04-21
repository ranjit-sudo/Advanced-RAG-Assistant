# API Interview Narration Mode (Phase 2)

Use this to explain your backend confidently in interviews.

## 1) 30-Second Pitch

"This is a production-leaning RAG backend with modular architecture.  
I split route handling, service orchestration, and infrastructure adapters for testability.  
Ingestion stores chunk embeddings in Chroma and entity relations in Neo4j.  
Query supports dense/sparse/hybrid retrieval, enriches context with graph facts, and adds short-term conversation memory from Redis.  
Session is server-managed via secure cookie, and responses include source citations."

---

## 2) `/ingest` Narration

"`POST /ingest` validates file type and size, writes upload to temp storage, then delegates to `IngestionService`.  
Service computes hash for dedupe, replaces previous same-filename docs if content changed, parses and cleans text, applies chunking strategy, embeds in batch, and upserts chunks into Chroma.  
Then it extracts entities from each chunk and upserts graph structure in Neo4j."

### Why this is good design
- Dedupe prevents duplicate embedding cost.
- Chunk-level metadata enables filter accuracy and citation quality.
- Graph is built at ingest time, so query-time contextual expansion is fast.

### Edge cases you should mention
- Empty parsed content should be rejected.
- If Neo4j is unavailable, fall back behavior should be explicit (currently no-op fallback can preserve API availability).

---

## 3) `/query` Narration

"`POST /query` first resolves session using cookie.  
If no session cookie is present, backend generates one and sets it in response.

Then `QueryService` retrieves chunks based on mode:
- dense: embedding + vector similarity
- sparse: BM25 keyword ranking
- hybrid: dense + sparse, then RRF fusion and reranking.

After retrieval, service extracts entities from top chunks and fetches related facts from Neo4j.  
It also loads recent turns from Redis (sliding window).  
The LLM prompt receives three contexts: retrieved chunks, graph facts, and memory turns.  
After answering, service appends user and assistant turns back to Redis and refreshes TTL."

### Why this is strong
- Hybrid retrieval improves recall + precision.
- Graph context helps connect implicit relations not obvious from chunks alone.
- Memory enables coherent multi-turn Q&A without storing full chat history forever.

### Performance trade-off answer
"We keep latency bounded by small top-k, reranking only shortlist candidates, and using a memory window size cap.  
Current graph and memory calls are straightforward; next step is parallelizing external lookups more aggressively."

---

## 4) `/documents` Narration

"`GET /documents` is a fast metadata endpoint from manifest storage, intentionally separate from chunk retrieval to avoid expensive vector scans."

---

## 5) `/document/{id}` Narration

"Delete flow removes document chunks from Chroma and document-linked graph artifacts from Neo4j, plus manifest record cleanup.  
This keeps vector and graph layers aligned."

### Interview improvement point
"For stronger consistency across stores, I would add compensating retries or an outbox workflow."

---

## 6) `/health` Narration

"Health endpoint validates critical Azure configuration and returns degraded status if keys are missing.  
Next production step is dependency checks for Neo4j/Redis availability and latency."

---

## 7) High-Value Interview Q&A

- **Q: Why cookie session instead of client-provided session ID?**  
  A: Reduces client complexity, prevents accidental session misuse, and keeps ownership server-side.

- **Q: Why store memory in Redis?**  
  A: Low-latency state access, TTL support, survives app restart, and easy horizontal scaling.

- **Q: Why graph + vector both?**  
  A: Vector finds semantically relevant text; graph supplies relationship reasoning and contextual linking.

- **Q: How do you control hallucinations?**  
  A: Grounded prompt with explicit context-only rule + source citations in output.

---

## 8) Complexity Soundbite

"Vector retrieval is sublinear/index-backed in practice; sparse retrieval is closer to linear with corpus size in our current implementation.  
Fusion is linear over candidate list, and reranking cost scales with shortlist size.  
So the main knobs are `top_k`, rerank depth, and memory window."

---

## 9) What to Say About Testability

"I designed this with interface-first contracts (`GraphRepository`, `ConversationMemoryStore`, `SessionProvider`, etc.), so each service can be unit-tested with fake adapters.  
That let us test session cookie behavior, graph context merge, and memory write/read logic without real infra in most tests."

---

## 10) 60-Second Production Roadmap

"Phase 2 is functional and testable.  
Next upgrades are: async parallel external calls, stronger error budgets and retries, graph entity quality improvements (domain ontology + NLP model), observability (tracing/metrics), and stricter cross-store consistency handling."
