from __future__ import annotations

import math
import re
from dataclasses import dataclass


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"\s+", text.strip()) if token]


def _join_tokens(tokens: list[str]) -> str:
    return " ".join(tokens).strip()


@dataclass
class ChunkingConfig:
    strategy: str = "fixed"
    chunk_size: int = 512
    overlap: int = 50
    semantic_similarity_threshold: float = 0.45


class ChunkingStrategy:
    def split(self, text: str, config: ChunkingConfig) -> list[str]:
        strategy = config.strategy.lower()
        if strategy == "fixed":
            return fixed_size_chunking(text, config.chunk_size, config.overlap)
        if strategy == "sentence":
            return sentence_aware_chunking(text, config.chunk_size)
        if strategy == "semantic":
            return semantic_chunking(text, config.chunk_size, config.semantic_similarity_threshold)
        raise ValueError(f"Unsupported chunking strategy: {config.strategy}")


def fixed_size_chunking(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    tokens = _tokenize(text)
    if not tokens:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        chunk_tokens = tokens[start : start + chunk_size]
        if not chunk_tokens:
            continue
        chunks.append(_join_tokens(chunk_tokens))
    return chunks


def sentence_aware_chunking(text: str, chunk_size: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    buffer: list[str] = []
    buffer_tokens = 0

    for sentence in sentences:
        sentence_tokens = _tokenize(sentence)
        sentence_token_count = len(sentence_tokens)
        if sentence_token_count > chunk_size:
            if buffer:
                chunks.append(" ".join(buffer))
                buffer = []
                buffer_tokens = 0
            chunks.extend(fixed_size_chunking(sentence, chunk_size, overlap=max(10, math.floor(chunk_size * 0.1))))
            continue

        if buffer_tokens + sentence_token_count > chunk_size and buffer:
            chunks.append(" ".join(buffer))
            buffer = [sentence]
            buffer_tokens = sentence_token_count
        else:
            buffer.append(sentence)
            buffer_tokens += sentence_token_count

    if buffer:
        chunks.append(" ".join(buffer))
    return chunks


def semantic_chunking(text: str, chunk_size: int, similarity_threshold: float) -> list[str]:
    # Lightweight semantic grouping without external model dependency:
    # groups neighboring sentences by token overlap heuristic.
    if not 0 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return []

    chunks: list[list[str]] = [[sentences[0]]]
    for sentence in sentences[1:]:
        prev_sentence = chunks[-1][-1]
        overlap = _jaccard_similarity(_tokenize(prev_sentence), _tokenize(sentence))
        if overlap >= similarity_threshold:
            chunks[-1].append(sentence)
        else:
            chunks.append([sentence])

    final_chunks: list[str] = []
    for group in chunks:
        merged = " ".join(group)
        if len(_tokenize(merged)) > chunk_size:
            final_chunks.extend(fixed_size_chunking(merged, chunk_size, overlap=max(10, chunk_size // 10)))
        else:
            final_chunks.append(merged)
    return final_chunks


def _jaccard_similarity(a: list[str], b: list[str]) -> float:
    set_a = {t.lower() for t in a}
    set_b = {t.lower() for t in b}
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)
