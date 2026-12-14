"""CrossEncoder reranking with safe degradation if the model cannot load."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from config import Settings, settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    logger.info("Loading CrossEncoder reranker: %s", model_name)
    return CrossEncoder(model_name)


class CrossEncoderReranker:
    def __init__(
        self,
        cfg: Settings | None = None,
        model: Any | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self._model = model
        self.enabled = self.cfg.rerank_enabled if enabled is None else enabled
        self.last_error: str | None = None

    def _get_model(self):
        if self._model is None:
            self._model = _load_cross_encoder(self.cfg.rerank_model)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        candidate_limit: int | None = None,
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        candidate_limit = candidate_limit or self.cfg.rerank_candidates
        top_n = top_n or self.cfg.rerank_top_n
        pool = candidates[:candidate_limit]
        if not pool:
            return []
        if not self.enabled:
            ordered = pool[:top_n]
            for rank, item in enumerate(ordered, start=1):
                item["retrieval_rank"] = rank
                item["rerank_score"] = None
            return ordered

        try:
            model = self._get_model()
            pairs = [(query, str(item.get("text") or "")) for item in pool]
            scores = model.predict(pairs)
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            if len(scores) != len(pool):
                raise ValueError("Reranker returned a different number of scores than candidates")
            for item, score in zip(pool, scores, strict=True):
                item["rerank_score"] = float(score)
            ordered = sorted(
                pool,
                key=lambda item: float(item.get("rerank_score") or 0.0),
                reverse=True,
            )[:top_n]
            for rank, item in enumerate(ordered, start=1):
                item["retrieval_rank"] = rank
            self.last_error = None
            logger.info("CrossEncoder reranked %s candidates -> %s", len(pool), len(ordered))
            return ordered
        except Exception as exc:
            # Retrieval must still work when a local model is unavailable. The
            # degradation is logged and the fused order is retained.
            self.last_error = str(exc)
            logger.warning("Reranker unavailable, using RRF order: %s", exc)
            ordered = pool[:top_n]
            for rank, item in enumerate(ordered, start=1):
                item["retrieval_rank"] = rank
                item["rerank_score"] = None
            return ordered
