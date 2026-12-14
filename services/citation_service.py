"""Turn retrieved evidence into traceable citation objects.

Every citation is derived from an actual retrieved document. Page numbers and
URLs are copied, never invented. Unknown labels are rejected.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_LABEL_RE = re.compile(r"\[(KB\d+|WEB\d+)\]", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class CitationDraft(BaseModel):
    label: str
    source_type: str
    source_id: str | None = None
    source_name: str
    page_number: int | None = None
    url: str | None = None
    quoted_text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def referenced_labels(answer: str, used_source_labels: list[str] | None = None) -> list[str]:
    labels: list[str] = []
    for label in _LABEL_RE.findall(answer or ""):
        upper = label.upper()
        if upper not in labels:
            labels.append(upper)
    for label in used_source_labels or []:
        upper = str(label).upper().strip()
        if upper and upper not in labels:
            labels.append(upper)
    return labels


def _excerpt(text: str, answer: str, max_chars: int = 500) -> str:
    """Pick the sentence in the source chunk that best overlaps the answer."""
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    answer_tokens = {token.lower() for token in _WORD_RE.findall(answer)}
    best = text[:max_chars]
    best_score = -1
    for sentence in sentences:
        score = len(answer_tokens & {token.lower() for token in _WORD_RE.findall(sentence)})
        if score > best_score:
            best_score = score
            best = sentence
    return best[:max_chars]


def build_citations(
    *,
    answer: str,
    used_source_labels: list[str] | None,
    kb_sources: dict[str, dict[str, Any]],
    web_sources: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    labels = referenced_labels(answer, used_source_labels)
    citations: list[dict[str, Any]] = []
    for label in labels:
        if label in kb_sources:
            doc = kb_sources[label]
            metadata = dict(doc.get("metadata") or {})
            page = doc.get("page_number", metadata.get("page_number"))
            try:
                page = int(page) if page is not None else None
            except (TypeError, ValueError):
                page = None
            citations.append(
                CitationDraft(
                    label=label,
                    source_type="internal",
                    source_id=str(doc.get("source_id") or metadata.get("source_id") or "") or None,
                    source_name=str(
                        doc.get("source_name") or metadata.get("source_name") or "AYURIP knowledge base"
                    ),
                    page_number=page,
                    quoted_text=_excerpt(str(doc.get("text") or ""), answer),
                    metadata={
                        **metadata,
                        "chunk_id": doc.get("chunk_id") or metadata.get("chunk_id"),
                        "retrieval_rank": doc.get("retrieval_rank"),
                        "rerank_score": doc.get("rerank_score"),
                        "origin": "ayurip_knowledge_base",
                    },
                ).model_dump()
            )
        elif label in web_sources:
            result = web_sources[label]
            citations.append(
                CitationDraft(
                    label=label,
                    source_type="external",
                    source_id=None,
                    source_name=str(result.get("title") or result.get("url") or "External source"),
                    url=result.get("url"),
                    quoted_text=_excerpt(str(result.get("content") or ""), answer),
                    metadata={
                        "published_date": result.get("published_date"),
                        "origin": "external_web_search",
                        "provider": "tavily",
                        "score": result.get("score"),
                    },
                ).model_dump()
            )
        else:
            # The verifier should already have rejected this. Do not fabricate a
            # citation row for a label that was never retrieved.
            logger.warning("Dropping citation for unknown label %s", label)
    return citations


def citations_to_response(citations: list[Any]) -> list[dict[str, Any]]:
    """Serialise ORM Citation rows for API responses."""
    out: list[dict[str, Any]] = []
    for citation in citations:
        out.append(
            {
                "id": citation.id,
                "source_type": citation.source_type,
                "source_id": citation.source_id,
                "source_name": citation.source_name,
                "page_number": citation.page_number,
                "url": citation.url,
                "quoted_text": citation.quoted_text,
                "metadata": citation.citation_metadata,
                "created_at": citation.created_at,
            }
        )
    return out
