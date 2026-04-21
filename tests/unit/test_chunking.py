from app.domain.chunking import ChunkingConfig, ChunkingStrategy, fixed_size_chunking, sentence_aware_chunking


def test_fixed_size_chunking_with_overlap():
    text = " ".join(f"token{i}" for i in range(30))
    chunks = fixed_size_chunking(text=text, chunk_size=10, overlap=2)
    assert len(chunks) == 4
    assert chunks[0].split()[0] == "token0"
    assert chunks[1].split()[0] == "token8"


def test_sentence_aware_chunking_respects_boundaries():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = sentence_aware_chunking(text=text, chunk_size=8)
    assert len(chunks) >= 2
    assert chunks[0].endswith(".")


def test_chunking_strategy_switches_correctly():
    text = "A short sentence. Another short sentence."
    strategy = ChunkingStrategy()
    chunks = strategy.split(text, ChunkingConfig(strategy="semantic", chunk_size=30, overlap=5))
    assert len(chunks) >= 1
