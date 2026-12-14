"""Routing decisions for the AYURIP LangGraph workflow.

No TKDL, prior-art or patent-comparison routing exists in this application.
"""
from __future__ import annotations

from typing import Any


def route_after_scope(state: dict[str, Any], *, web_search_fallback: bool = False) -> str:
    if state.get("error"):
        return "escalation"
    scope = state.get("scope_result") or {}
    if not scope:
        return "escalation"
    if not scope.get("is_in_scope", False):
        return "web_search" if web_search_fallback else "escalation"
    if not scope.get("is_knowledge_question", True):
        return "web_search" if web_search_fallback else "escalation"
    return "retrieval"


def route_after_retrieval(state: dict[str, Any]) -> str:
    if state.get("error"):
        return "escalation"
    if state.get("needs_web"):
        return "web_search"
    if state.get("context_sufficient") and state.get("retrieved_documents"):
        return "answer"
    return "escalation"


def route_after_web(state: dict[str, Any]) -> str:
    if state.get("web_results"):
        return "answer"
    # Tavily failure must not break an answer that the internal KB can support.
    if state.get("context_sufficient") and state.get("retrieved_documents"):
        return "answer"
    return "escalation"


def route_after_answer(state: dict[str, Any]) -> str:
    if state.get("error") or not state.get("draft_answer"):
        return "escalation"
    return "verifier"


def route_after_verifier(state: dict[str, Any], max_retries: int) -> str:
    if state.get("error") and not state.get("verification_result"):
        return "escalation"
    verification = state.get("verification_result") or {}
    if verification.get("is_valid"):
        return "finalize"
    if verification.get("recommended_action") == "escalate":
        return "escalation"
    retries = int(state.get("retry_count") or 0)
    if retries <= max_retries:
        return "answer"
    return "escalation"
