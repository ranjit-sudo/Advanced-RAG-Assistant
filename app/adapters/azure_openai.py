from __future__ import annotations

from openai import AzureOpenAI

from app.core.config import Settings
from app.domain.interfaces import ChatProvider, EmbeddingProvider
from app.domain.models import GraphFact, MemoryTurn, RetrievalResult


class AzureOpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, settings: Settings) -> None:
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_embedding_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_embedding_endpoint,
        )
        self.deployment = settings.azure_openai_embedding_deployment

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.deployment,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.deployment,
            input=[query],
        )
        return response.data[0].embedding


class AzureOpenAIChatProvider(ChatProvider):
    def __init__(self, settings: Settings) -> None:
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_chat_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_chat_endpoint,
        )
        self.deployment = settings.azure_openai_chat_deployment

    def answer_with_context(
        self,
        query: str,
        context_chunks: list[RetrievalResult],
        graph_facts: list[GraphFact] | None = None,
        memory_turns: list[MemoryTurn] | None = None,
    ) -> str:
        formatted_context = "\n\n".join(
            f"[source={item.metadata.get('source_filename')}, page={item.metadata.get('page_number')}] {item.text}"
            for item in context_chunks
        )
        formatted_graph_context = "\n".join(
            f"{fact.source_entity} -[{fact.relation}]-> {fact.target_entity} (weight={fact.weight})"
            for fact in (graph_facts or [])
        )
        formatted_memory = "\n".join(
            f"{turn.role}: {turn.content}"
            for turn in reversed(memory_turns or [])
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer only from provided context. "
                    "If answer is not in context, respond with: I don't know."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation Memory:\n{formatted_memory}\n\n"
                    f"Retrieved Context:\n{formatted_context}\n\n"
                    f"Graph Context:\n{formatted_graph_context}\n\n"
                    f"Question:\n{query}\n\nAnswer:"
                ),
            },
        ]
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=0.0,
        )
        return response.choices[0].message.content or "I don't know."
