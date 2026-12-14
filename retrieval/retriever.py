"""Unified hybrid retrieval interface.

The rest of the application calls ``RetrievalPipeline.retrieve`` and never needs
to know about Pinecone, BM25, RRF or CrossEncoders.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from config import Settings, settings
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.models import RetrievalConfigurationError, RetrievalUnavailableError
from retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        dense: DenseRetriever | None = None,
        bm25: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.dense = dense or DenseRetriever(self.cfg)
        self.bm25 = bm25 or BM25Retriever(self.cfg)
        self.reranker = reranker or CrossEncoderReranker(self.cfg)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            logger.warning("Retrieval called with an empty query")
            return []
        top_k = top_k or self.cfg.retrieval_top_k

        # Dense is mandatory: a Pinecone outage must be reported, not hidden.
        dense_results = self.dense.search(
            query, top_k=max(self.cfg.dense_top_k, top_k), filters=filters
        )
        try:
            bm25_results = self.bm25.search(
                query, top_k=max(self.cfg.bm25_top_k, top_k), filters=filters
            )
        except RetrievalConfigurationError as exc:
            logger.error("Sparse retrieval unavailable: %s", exc)
            raise RetrievalConfigurationError(
                f"Hybrid retrieval cannot run: {exc}"
            ) from exc

        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            rrf_k=self.cfg.rrf_k,
            limit=max(self.cfg.rerank_candidates, top_k),
        )
        if not fused:
            logger.info("No candidates retrieved for query")
            return []

        final = self.reranker.rerank(
            query,
            fused,
            candidate_limit=self.cfg.rerank_candidates,
            top_n=top_k,
        )
        logger.info("Hybrid retrieval final result count: %s", len(final))
        return final


@lru_cache(maxsize=1)
def get_retrieval_pipeline() -> RetrievalPipeline:
    return RetrievalPipeline()


def retrieve_context(
    query: str,
    *,
    top_k: int | None = None,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convenience wrapper for callers that do not need dependency injection."""
    return get_retrieval_pipeline().retrieve(query, top_k=top_k, filters=filters)


__all__ = [
    "RetrievalPipeline",
    "RetrievalUnavailableError",
    "RetrievalConfigurationError",
    "get_retrieval_pipeline",
    "retrieve_context",
]
