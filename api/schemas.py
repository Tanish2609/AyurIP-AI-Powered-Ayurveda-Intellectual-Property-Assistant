"""API request/response schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=8000)
    user_id: str | None = Field(default=None, max_length=128)


class TraceItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    agent: str
    status: str
    detail: str | None = None
    at: str | None = None


class VerificationOut(BaseModel):
    is_valid: bool = False
    needs_revision: bool = False
    issues: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_issues: list[str] = Field(default_factory=list)
    recommended_action: str | None = None


class CitationOut(BaseModel):
    id: str
    source_type: str
    source_id: str | None = None
    source_name: str
    page_number: int | None = None
    url: str | None = None
    quoted_text: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: datetime | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    status: str
    citations: list[CitationOut] = Field(default_factory=list)
    verification: VerificationOut | None = None
    requires_escalation: bool = False
    retry_count: int = 0
    trace: list[TraceItem] = Field(default_factory=list)


class SessionSummary(BaseModel):
    id: str
    user_id: str | None = None
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class AnswerOut(BaseModel):
    id: str
    status: str
    verification_status: str
    created_at: datetime
    citations: list[CitationOut] = Field(default_factory=list)


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime
    answer: AnswerOut | None = None


class SessionDetail(BaseModel):
    id: str
    user_id: str | None = None
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    api: str
    database: dict[str, Any]
    pinecone: dict[str, Any]
    llm: dict[str, Any]
    tavily: dict[str, Any]
    retrieval: dict[str, Any]
