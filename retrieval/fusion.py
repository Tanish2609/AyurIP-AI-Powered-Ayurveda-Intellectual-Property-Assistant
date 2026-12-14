"""Reciprocal Rank Fusion for dense and sparse retrieval."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _ranked(results: list[dict[str, Any]], field: str) -> list[tuple[int, dict[str, Any]]]:
    return [(rank, result) for rank, result in enumerate(results, start=1) if result]


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse ranked lists. Deduplicates by chunk_id and preserves both ranks."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    fused: dict[str, dict[str, Any]] = {}
    for rank, result in _ranked(dense_results, "dense_rank"):
        chunk_id = str(result.get("chunk_id") or "")
        if not chunk_id:
            continue
        entry = fused.setdefault(
            chunk_id,
            {
                **result,
                "dense_rank": rank,
                "bm25_rank": None,
                "dense_score": result.get("dense_score"),
                "bm25_score": None,
                "rrf_score": 0.0,
                "rerank_score": None,
                "retriever": "hybrid",
            },
        )
        entry["dense_rank"] = rank
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, result in _ranked(bm25_results, "bm25_rank"):
        chunk_id = str(result.get("chunk_id") or "")
        if not chunk_id:
            continue
        if chunk_id not in fused:
            fused[chunk_id] = {
                **result,
                "dense_rank": None,
                "bm25_rank": rank,
                "dense_score": None,
                "bm25_score": result.get("bm25_score"),
                "rrf_score": 0.0,
                "rerank_score": None,
                "retriever": "hybrid",
            }
        entry = fused[chunk_id]
        entry["bm25_rank"] = rank
        entry["bm25_score"] = result.get("bm25_score", entry.get("bm25_score"))
        # Prefer the dense copy's text/metadata, but never lose a sparse-only hit.
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    ordered = sorted(
        fused.values(),
        key=lambda item: (-float(item.get("rrf_score") or 0.0), item.get("dense_rank") or 10**9),
    )
    if limit is not None:
        ordered = ordered[:limit]
    for final_rank, item in enumerate(ordered, start=1):
        item["retrieval_rank"] = final_rank
    logger.info(
        "RRF fused %s dense + %s sparse -> %s unique candidates",
        len(dense_results),
        len(bm25_results),
        len(ordered),
    )
    return ordered
