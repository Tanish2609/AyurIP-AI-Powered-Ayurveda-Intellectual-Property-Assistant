"""Chunk IDs, chunk metadata and validation.

Metadata is deliberately conservative: optional fields remain null rather than
being invented. ``is_verified`` is False because ingestion is not human review.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug[:60] or "source"


def stable_source_id(source_name: str) -> str:
    digest = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:8]
    stem = source_name.rsplit(".", 1)[0]
    return f"{slugify(stem)}-{digest}"


def stable_chunk_id(source_id: str, page_number: int, text: str) -> str:
    """Content-addressed ID: identical source/page/text -> identical ID.

    Re-ingesting unchanged content therefore overwrites the same vectors instead
    of creating duplicates. Changed content gets a new ID; the build command
    removes the superseded ID for that source.
    """
    digest = hashlib.sha1(f"{source_id}\n{page_number}\n{text}".encode("utf-8")).hexdigest()
    return f"{source_id}-p{page_number}-{digest[:20]}"


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class ChunkMetadata(BaseModel):
    source_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    topic: str | None = None
    category: str | None = None
    jurisdiction: str | None = None
    document_version: str | None = None
    document_id: str | None = None
    # Fact-level fields are populated only for the curated AYURIP knowledge
    # base, whose entries have stable IDs such as PAT-03 and NDPS-01.
    fact_id: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    verify_flag: bool = False
    is_verified: bool = False
    content_hash: str = Field(min_length=8)
    char_count: int = Field(ge=0)
    title: str | None = None
    ingested_at: str | None = None

    @field_validator("is_verified")
    @classmethod
    def _never_claim_verification(cls, value: bool) -> bool:
        if value is not False:
            raise ValueError("Ingestion cannot mark a source as human-verified")
        return value


class Chunk(BaseModel):
    chunk_id: str
    text: str = Field(min_length=1)
    metadata: ChunkMetadata

    def to_record(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata.model_dump(),
        }


def build_metadata(
    *,
    source_id: str,
    source_name: str,
    page_number: int,
    chunk_id: str,
    text: str,
    title: str | None,
    category: str | None = None,
    topic: str | None = None,
    jurisdiction: str | None = None,
    document_version: str | None = None,
    document_id: str | None = None,
    fact_id: str | None = None,
    source_ids: list[str] | None = None,
    verify_flag: bool = False,
) -> dict[str, Any]:
    metadata = ChunkMetadata(
        source_id=source_id,
        source_name=source_name,
        page_number=page_number,
        chunk_id=chunk_id,
        topic=topic,
        category=category,
        jurisdiction=jurisdiction,
        document_version=document_version,
        document_id=document_id,
        fact_id=fact_id,
        source_ids=source_ids or [],
        verify_flag=verify_flag,
        is_verified=False,
        content_hash=content_hash(text),
        char_count=len(text),
        title=title,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    return metadata.model_dump()


def validate_chunk_record(record: dict[str, Any]) -> Chunk:
    try:
        return Chunk.model_validate(record)
    except Exception as exc:
        raise ValueError(f"Invalid chunk record: {exc}") from exc


def pinecone_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten metadata and drop nulls. Pinecone rejects null values and nested
    objects. ``text`` is stored separately by PineconeVectorStore."""
    meta = dict(record.get("metadata") or {})
    meta["chunk_id"] = record["chunk_id"]
    return {k: v for k, v in meta.items() if v is not None}
