from __future__ import annotations

from functools import lru_cache

from app.adapters.azure_openai import AzureOpenAIChatProvider, AzureOpenAIEmbeddingProvider
from app.adapters.chroma_repository import ChromaVectorRepository
from app.adapters.entity_extractor import RegexEntityExtractor
from app.adapters.neo4j_repository import Neo4jGraphRepository
from app.adapters.noop import InMemoryConversationMemoryStore, NoopGraphRepository
from app.adapters.redis_memory import RedisConversationMemoryStore
from app.adapters.reranker import CrossEncoderReranker
from app.core.config import Settings, get_settings
from app.domain.chunking import ChunkingStrategy
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService
from app.services.session_service import CookieSessionProvider


@lru_cache(maxsize=1)
def get_vector_repository() -> ChromaVectorRepository:
    return ChromaVectorRepository(get_settings())


@lru_cache(maxsize=1)
def get_embedding_provider() -> AzureOpenAIEmbeddingProvider:
    return AzureOpenAIEmbeddingProvider(get_settings())


@lru_cache(maxsize=1)
def get_chat_provider() -> AzureOpenAIChatProvider:
    return AzureOpenAIChatProvider(get_settings())


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()


@lru_cache(maxsize=1)
def get_entity_extractor() -> RegexEntityExtractor:
    return RegexEntityExtractor()


@lru_cache(maxsize=1)
def get_graph_repository() -> Neo4jGraphRepository | NoopGraphRepository:
    settings = get_settings()
    if not settings.neo4j_password:
        return NoopGraphRepository()
    return Neo4jGraphRepository(settings)


@lru_cache(maxsize=1)
def get_memory_store() -> RedisConversationMemoryStore | InMemoryConversationMemoryStore:
    settings = get_settings()
    try:
        return RedisConversationMemoryStore(settings)
    except Exception:
        return InMemoryConversationMemoryStore(window_size=settings.memory_window_size)


@lru_cache(maxsize=1)
def get_session_provider() -> CookieSessionProvider:
    return CookieSessionProvider()


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return IngestionService(
        embedding_provider=get_embedding_provider(),
        vector_repository=get_vector_repository(),
        chunking_strategy=ChunkingStrategy(),
        entity_extractor=get_entity_extractor(),
        graph_repository=get_graph_repository(),
    )


@lru_cache(maxsize=1)
def get_query_service() -> QueryService:
    settings: Settings = get_settings()
    return QueryService(
        embedding_provider=get_embedding_provider(),
        vector_repository=get_vector_repository(),
        reranker=get_reranker(),
        chat_provider=get_chat_provider(),
        rrf_k=settings.rrf_k,
        graph_repository=get_graph_repository(),
        entity_extractor=get_entity_extractor(),
        memory_store=get_memory_store(),
        memory_window_size=settings.memory_window_size,
    )
