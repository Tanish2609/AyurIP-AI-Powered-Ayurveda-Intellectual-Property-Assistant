"""Typed agent inputs/outputs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ScopeDecision(BaseModel):
    is_in_scope: bool = False
    is_knowledge_question: bool = True
    requires_escalation: bool = False
    wants_external_search: bool = False
    risk_level: Literal["low", "medium", "high"] = "low"
    reason: str = ""


class RetrievalQuery(BaseModel):
    search_query: str = ""
    reason: str = ""


class RetrievalAssessment(BaseModel):
    context_sufficient: bool = False
    needs_external_search: bool = False
    web_query: str = ""
    reason: str = ""


class AnswerDraft(BaseModel):
    answer: str = ""
    used_source_labels: list[str] = Field(default_factory=list)
    limitations: str = ""
    confidence: Literal["low", "medium", "high"] = "low"


class VerificationResult(BaseModel):
    is_valid: bool = False
    needs_revision: bool = True
    issues: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_issues: list[str] = Field(default_factory=list)
    recommended_action: Literal["pass", "revise", "escalate"] = "revise"
