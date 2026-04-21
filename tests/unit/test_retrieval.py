from app.domain.models import QueryFilters, RetrievalResult
from app.domain.retrieval import BM25Retriever, RRFusion, apply_metadata_filters


def test_bm25_returns_ranked_results():
    corpus = [
        RetrievalResult(chunk_id="1", text="leave policy for employees", metadata={}, score=0.0),
        RetrievalResult(chunk_id="2", text="finance budget report", metadata={}, score=0.0),
    ]
    retriever = BM25Retriever(corpus)
    results = retriever.search("leave policy", top_k=1)
    assert len(results) == 1
    assert results[0].chunk_id == "1"


def test_rrf_fusion_combines_dense_and_sparse():
    dense = [
        RetrievalResult(chunk_id="a", text="A", metadata={}, score=0.9),
        RetrievalResult(chunk_id="b", text="B", metadata={}, score=0.8),
    ]
    sparse = [
        RetrievalResult(chunk_id="b", text="B", metadata={}, score=5.0),
        RetrievalResult(chunk_id="c", text="C", metadata={}, score=4.5),
    ]
    fused = RRFusion(k=60).combine([dense, sparse], top_k=3)
    assert len(fused) == 3
    assert fused[0].chunk_id == "b"


def test_metadata_filters():
    items = [
        RetrievalResult(
            chunk_id="1",
            text="policy",
            metadata={"department": "HR", "doc_date": "2024-02-01", "source_filename": "hr.txt"},
            score=0.1,
        ),
        RetrievalResult(
            chunk_id="2",
            text="budget",
            metadata={"department": "Finance", "doc_date": "2023-01-01", "source_filename": "fin.txt"},
            score=0.2,
        ),
    ]
    filtered = apply_metadata_filters(
        items,
        QueryFilters(department="HR", year=2024, source_filename="hr.txt"),
    )
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "1"
