"""Shared retrieval contracts."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RetrievalError(RuntimeError):
    """Base retrieval failure."""


class RetrievalUnavailableError(RetrievalError):
    """The vector store or a required retrieval dependency is unavailable."""


class RetrievalConfigurationError(RetrievalError):
    """The local corpus or retrieval configuration is not ready."""


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source_id: str | None = None
    source_name: str = "Unknown source"
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_rank: int = 0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retriever: str = "hybrid"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def normalise_metadata(document_metadata: dict[str, Any] | None) -> dict[str, Any]:
    metadata = dict(document_metadata or {})
    metadata.pop("text", None)
    return metadata


def chunk_id_from_metadata(metadata: dict[str, Any], text: str, source_name: str, page: int | None) -> str:
    if metadata.get("chunk_id"):
        return str(metadata["chunk_id"])
    import hashlib

    digest = hashlib.sha1(f"{source_name}\n{page}\n{text}".encode("utf-8")).hexdigest()
    return f"legacy-{digest[:20]}"


def result_from_document(
    *,
    chunk_id: str,
    text: str,
    metadata: dict[str, Any],
    retrieval_rank: int,
    retriever: str,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source_id=metadata.get("source_id"),
        source_name=str(metadata.get("source_name") or "Unknown source"),
        page_number=metadata.get("page_number"),
        metadata=metadata,
        retrieval_rank=retrieval_rank,
        retriever=retriever,
    )
