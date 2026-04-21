from app.domain.models import GraphEntity, GraphFact, MemoryTurn, RetrievalResult
from app.services.query_service import QueryService


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0]


class FakeVectorRepo:
    def dense_search(self, query_embedding: list[float], top_k: int, filters=None):
        _ = (query_embedding, top_k, filters)
        return [
            RetrievalResult(
                chunk_id="c1",
                text="Leave Policy applies to HR Department.",
                metadata={"source_filename": "hr.txt", "page_number": 1},
                score=0.9,
            )
        ]

    def list_chunks(self, filters=None):
        _ = filters
        return []


class FakeReranker:
    def rerank(self, query: str, candidates, top_k: int):
        _ = (query, top_k)
        return candidates[:top_k]


class FakeChatProvider:
    def answer_with_context(self, query, context_chunks, graph_facts=None, memory_turns=None):
        _ = (query, context_chunks, graph_facts, memory_turns)
        return "grounded answer"


class FakeEntityExtractor:
    def extract(self, text: str):
        _ = text
        return [GraphEntity(name="Leave Policy", entity_type="Policy"), GraphEntity(name="HR Department", entity_type="Department")]


class FakeGraphRepo:
    def upsert_chunk_entities(self, document_id: str, chunk_id: str, entities):
        _ = (document_id, chunk_id, entities)

    def get_related_facts(self, entities: list[str], limit: int = 10):
        _ = (entities, limit)
        return [GraphFact(source_entity="Leave Policy", relation="RELATED_TO", target_entity="HR Department", weight=3)]

    def delete_document_entities(self, document_id: str):
        _ = document_id


class FakeMemoryStore:
    def __init__(self):
        self.turns = {}

    def get_recent_turns(self, session_id: str, limit: int):
        return self.turns.get(session_id, [])[:limit]

    def append_turn(self, session_id: str, turn: MemoryTurn):
        self.turns.setdefault(session_id, []).insert(0, turn)


def test_query_service_returns_graph_and_memory_context():
    memory_store = FakeMemoryStore()
    memory_store.append_turn("s1", MemoryTurn(role="user", content="old question"))

    service = QueryService(
        embedding_provider=FakeEmbeddingProvider(),
        vector_repository=FakeVectorRepo(),
        reranker=FakeReranker(),
        chat_provider=FakeChatProvider(),
        graph_repository=FakeGraphRepo(),
        entity_extractor=FakeEntityExtractor(),
        memory_store=memory_store,
        memory_window_size=5,
    )
    answer, results, graph_facts, memory_turns = service.answer_query(
        query="What is leave policy?",
        top_k=3,
        mode="dense",
        session_id="s1",
    )
    assert answer == "grounded answer"
    assert len(results) == 1
    assert len(graph_facts) == 1
    assert len(memory_turns) >= 1
    assert memory_store.turns["s1"][0].role == "assistant"
