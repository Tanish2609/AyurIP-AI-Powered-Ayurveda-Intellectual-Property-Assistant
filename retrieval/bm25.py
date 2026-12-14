"""BM25 sparse retrieval over the same chunk corpus used for dense indexing.

The corpus is ``data/processed/chunks.jsonl`` written by the ingestion command.
It is read once and cached until the file changes, so the sparse index cannot
silently drift from the dense corpus. BM25L is used because its IDF remains
positive on small corpora, where BM25Okapi can collapse to all-zero scores.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from config import Settings, settings
from retrieval.models import (
    RetrievalConfigurationError,
    normalise_metadata,
    result_from_document,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text or "")]


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key.startswith("$"):
            # Logical operators are not supported locally; refuse rather than
            # returning silently incorrect matches.
            raise RetrievalConfigurationError(
                f"BM25 filter operator '{key}' is not supported; use equality or $in"
            )
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if "$in" in expected and actual not in expected["$in"]:
                return False
            if "$ne" in expected and actual == expected["$ne"]:
                return False
            if "$exists" in expected and (actual is not None) != bool(expected["$exists"]):
                return False
            unsupported = set(expected) - {"$in", "$ne", "$exists"}
            if unsupported:
                raise RetrievalConfigurationError(
                    f"Unsupported BM25 filter operators: {sorted(unsupported)}"
                )
        elif actual != expected:
            return False
    return True


class _CorpusCache:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.path: Path | None = None
        self.signature: tuple[float, int] | None = None
        self.records: list[dict[str, Any]] = []
        self.bm25: Any = None


_CACHE = _CorpusCache()


class BM25Retriever:
    def __init__(self, cfg: Settings | None = None, corpus_path: Path | None = None) -> None:
        self.cfg = cfg or settings
        self.corpus_path = corpus_path or self.cfg.chunks_path

    def _load(self) -> tuple[list[dict[str, Any]], Any]:
        path = Path(self.corpus_path)
        if not path.exists():
            raise RetrievalConfigurationError(
                f"BM25 corpus not found at {path}. Run the ingestion build command first."
            )
        stat = path.stat()
        signature = (stat.st_mtime, stat.st_size)
        with _CACHE.lock:
            if (
                _CACHE.path == path
                and _CACHE.signature == signature
                and _CACHE.bm25 is not None
            ):
                return _CACHE.records, _CACHE.bm25

            records: list[dict[str, Any]] = []
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RetrievalConfigurationError(
                            f"Invalid JSON in BM25 corpus at line {line_number}: {exc}"
                        ) from exc
                    if not record.get("chunk_id") or not record.get("text"):
                        raise RetrievalConfigurationError(
                            f"Chunk at line {line_number} is missing chunk_id or text"
                        )
                    records.append(record)

            if not records:
                raise RetrievalConfigurationError(f"BM25 corpus is empty: {path}")

            try:
                from rank_bm25 import BM25L
            except ImportError as exc:  # pragma: no cover
                raise RetrievalConfigurationError(
                    "rank-bm25 is not installed; install project dependencies"
                ) from exc

            tokenized = [tokenize(record["text"]) for record in records]
            if not any(tokenized):
                raise RetrievalConfigurationError("BM25 corpus contains no indexable tokens")
            # BM25L is a BM25 variant whose IDF stays positive on very small
            # corpora. BM25Okapi's epsilon floor collapses to zero there, which
            # would silently disable sparse retrieval for a small KB.
            bm25 = BM25L(tokenized)
            _CACHE.path = path
            _CACHE.signature = signature
            _CACHE.records = records
            _CACHE.bm25 = bm25
            logger.info("Built BM25 index over %s chunks from %s", len(records), path)
            return records, bm25

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            return []
        top_k = top_k or self.cfg.bm25_top_k
        records, bm25 = self._load()
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        candidates = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)

        results: list[dict[str, Any]] = []
        for index, score in candidates:
            if len(results) >= top_k:
                break
            if score <= 0:
                continue
            record = records[index]
            metadata = normalise_metadata(record.get("metadata"))
            if not _matches_filters(metadata, filters):
                continue
            result = result_from_document(
                chunk_id=record["chunk_id"],
                text=record["text"],
                metadata=metadata,
                retrieval_rank=len(results) + 1,
                retriever="bm25",
            )
            payload = result.model_dump()
            payload["bm25_rank"] = len(results) + 1
            payload["bm25_score"] = float(score)
            results.append(payload)
        logger.info("BM25 retrieval returned %s chunks", len(results))
        return results
