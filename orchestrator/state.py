"""Typed LangGraph conversation state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ConversationState(TypedDict, total=False):
    session_id: str
    user_id: str | None
    messages: list[Any]
    user_query: str

    scope_result: dict[str, Any] | None
    retrieval_query: str | None
    retrieval_filters: dict[str, Any] | None

    retrieved_documents: list[dict[str, Any]]
    web_results: list[dict[str, Any]]
    web_error: str | None

    context_sufficient: bool
    needs_web: bool
    web_query: str | None

    draft_answer: str | None
    final_answer: str | None
    used_source_labels: list[str]
    limitations: str | None
    confidence: str | None
    citations: list[dict[str, Any]]

    verification_result: dict[str, Any] | None
    retry_count: int

    requires_escalation: bool
    escalation_reason: str | None
    status: str
    error: str | None

    # Agent execution trace is append-only; agents return only their own entries.
    trace: Annotated[list[dict[str, Any]], operator.add]
