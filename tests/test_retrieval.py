from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.models import RetrievalConfigurationError, RetrievalUnavailableError
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import RetrievalPipeline


def _write_corpus(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


def _record(chunk_id: str, text: str, source_id: str = "s1", page: int = 1) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "chunk_id": chunk_id,
            "source_id": source_id,
            "source_name": "Source document",
            "page_number": page,
            "is_verified": False,
        },
    }


def test_bm25_retrieves_and_preserves_metadata(tmp_path: Path):
    corpus = _write_corpus(
        tmp_path / "chunks.jsonl",
        [
            _record("c1", "Ashwagandha is discussed in Ayurvedic literature."),
            _record("c2", "Geographical indications protect regional product names.", source_id="s2"),
        ],
    )
    retriever = BM25Retriever(corpus_path=corpus)
    results = retriever.search("ashwagandha", top_k=5)
    assert results
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["metadata"]["source_id"] == "s1"
    assert results[0]["bm25_rank"] == 1
    assert results[0]["retriever"] == "bm25"


def test_bm25_metadata_filter(tmp_path: Path):
    corpus = _write_corpus(
        tmp_path / "chunks.jsonl",
        [
            _record("c1", "Traditional knowledge documentation.", source_id="s1"),
            _record("c2", "Traditional knowledge documentation.", source_id="s2"),
        ],
    )
    results = BM25Retriever(corpus_path=corpus).search(
        "traditional knowledge", top_k=10, filters={"source_id": "s2"}
    )
    assert [r["chunk_id"] for r in results] == ["c2"]


def test_bm25_missing_corpus_is_clear_error(tmp_path: Path):
    with pytest.raises(RetrievalConfigurationError, match="corpus not found"):
        BM25Retriever(corpus_path=tmp_path / "missing.jsonl").search("anything")


def test_rrf_fuses_and_removes_duplicates():
    dense = [
        {"chunk_id": "a", "text": "A", "retrieval_rank": 1},
        {"chunk_id": "b", "text": "B", "retrieval_rank": 2},
    ]
    bm25 = [
        {"chunk_id": "b", "text": "B", "retrieval_rank": 1, "bm25_score": 2.0},
        {"chunk_id": "c", "text": "C", "retrieval_rank": 2, "bm25_score": 1.0},
    ]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60)
    assert [item["chunk_id"] for item in fused] == ["b", "a", "c"]
    assert len(fused) == 3
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["bm25_rank"] == 1
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]
    assert [item["retrieval_rank"] for item in fused] == [1, 2, 3]


class _FakeCrossEncoder:
    def predict(self, pairs):
        # Deterministic scores based on text content.
        return [0.9 if text.startswith("relevant") else 0.1 for _, text in pairs]


class _ExplodingCrossEncoder:
    def predict(self, pairs):
        raise RuntimeError("model unavailable")


def test_reranker_sorts_and_limits():
    reranker = CrossEncoderReranker(enabled=True, model=_FakeCrossEncoder())
    candidates = [
        {"chunk_id": "low", "text": "irrelevant"},
        {"chunk_id": "high", "text": "relevant evidence"},
    ]
    out = reranker.rerank("q", candidates, candidate_limit=10, top_n=1)
    assert len(out) == 1
    assert out[0]["chunk_id"] == "high"
    assert out[0]["rerank_score"] == 0.9


def test_reranker_degrades_to_rrf_order():
    reranker = CrossEncoderReranker(enabled=True, model=_ExplodingCrossEncoder())
    candidates = [{"chunk_id": "a", "text": "one"}, {"chunk_id": "b", "text": "two"}]
    out = reranker.rerank("q", candidates, top_n=2)
    assert [item["chunk_id"] for item in out] == ["a", "b"]
    assert out[0]["rerank_score"] is None
    assert reranker.last_error


def test_reranker_disabled_returns_fused_order():
    reranker = CrossEncoderReranker(enabled=False)
    out = reranker.rerank("q", [{"chunk_id": "a", "text": "x"}], top_n=1)
    assert out[0]["chunk_id"] == "a"


class _FakeDense:
    def __init__(self, results=None, exc: Exception | None = None):
        self.results = results or []
        self.exc = exc
        self.calls = []

    def search(self, query, *, top_k=None, filters=None):
        self.calls.append((query, top_k, filters))
        if self.exc:
            raise self.exc
        return self.results


class _FakeBM25:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, query, *, top_k=None, filters=None):
        return self.results


def test_pipeline_fuses_deduplicates_and_reranks():
    dense = _FakeDense(
        [
            {"chunk_id": "a", "text": "relevant A", "retrieval_rank": 1},
            {"chunk_id": "b", "text": "B", "retrieval_rank": 2},
        ]
    )
    bm25 = _FakeBM25(
        [
            {"chunk_id": "b", "text": "B", "retrieval_rank": 1, "bm25_score": 4.0},
            {"chunk_id": "c", "text": "relevant C", "retrieval_rank": 2, "bm25_score": 2.0},
        ]
    )
    pipeline = RetrievalPipeline(
        dense=dense,
        bm25=bm25,
        reranker=CrossEncoderReranker(enabled=True, model=_FakeCrossEncoder()),
    )
    results = pipeline.retrieve("query", top_k=3, filters={"source_id": "s1"})
    assert len({item["chunk_id"] for item in results}) == 3
    assert dense.calls[0][2] == {"source_id": "s1"}
    assert results[0]["chunk_id"] == "a"
    assert results[0]["retrieval_rank"] == 1


def test_pipeline_reports_dense_unavailable():
    pipeline = RetrievalPipeline(
        dense=_FakeDense(exc=RetrievalUnavailableError("pinecone down")),
        bm25=_FakeBM25(),
        reranker=CrossEncoderReranker(enabled=False),
    )
    with pytest.raises(RetrievalUnavailableError, match="pinecone down"):
        pipeline.retrieve("query")


class _FakeStoreRetriever:
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, query):
        return self.documents


class _FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.kwargs = None

    def as_retriever(self, **kwargs):
        self.kwargs = kwargs
        return _FakeStoreRetriever(self.documents)


def test_dense_retriever_normalises_documents():
    store = _FakeVectorStore(
        [
            Document(
                page_content="Ashwagandha evidence.",
                metadata={
                    "chunk_id": "c1",
                    "source_id": "s1",
                    "source_name": "Source",
                    "page_number": 3,
                },
            )
        ]
    )
    results = DenseRetriever(vector_store=store).search("query", top_k=4)
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["page_number"] == 3
    assert results[0]["retriever"] == "dense"
    assert store.kwargs["search_kwargs"]["k"] == 4


def test_dense_retriever_empty_query_returns_empty():
    assert DenseRetriever(vector_store=_FakeVectorStore([])).search("   ") == []


def test_dense_retriever_wraps_failures():
    class _BrokenStore:
        def as_retriever(self, **kwargs):
            raise RuntimeError("connection lost")

    with pytest.raises(RetrievalUnavailableError, match="connection lost"):
        DenseRetriever(vector_store=_BrokenStore()).search("query")
