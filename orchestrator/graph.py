"""AYURIP LangGraph workflow.

    START -> scope_guard -> (scope route) -> retrieval -> (evidence route)
          -> [web_search] -> answer -> verifier -> (verify route)
          -> finalize | answer revision | escalation -> END

Every node catches its own failures and produces a predictable terminal state.
The graph is compiled with dependency injection so tests can replace agents and
services without touching the real workflow.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.answer_agent import AnswerAgent
from agents.base import build_evidence_bundle
from agents.escalation_agent import EscalationAgent
from agents.retrieval_agent import RetrievalAgent
from agents.scope_guard import ScopeGuardAgent
from agents.verifier_agent import VerifierAgent
from config import Settings, settings
from orchestrator.router import (
    route_after_answer,
    route_after_retrieval,
    route_after_scope,
    route_after_verifier,
    route_after_web,
)
from orchestrator.state import ConversationState
from services.citation_service import build_citations
from services.web_search import WebSearchService

logger = logging.getLogger(__name__)


def _trace(name: str, status: str, detail: str) -> dict[str, Any]:
    from datetime import datetime, timezone

    return {
        "agent": name,
        "status": status,
        "detail": detail,
        "at": datetime.now(timezone.utc).isoformat(),
    }


def _safe_agent_node(agent: Any, node_name: str):
    def node(state: dict[str, Any]) -> dict[str, Any]:
        try:
            return agent.run(state)
        except Exception as exc:
            logger.exception("Agent node %s failed", node_name)
            return {
                "error": f"{node_name} failed: {exc}",
                "requires_escalation": True,
                "trace": [_trace(node_name, "error", str(exc))],
            }

    return node


def _web_search_node(service: WebSearchService):
    def node(state: dict[str, Any]) -> dict[str, Any]:
        query = (
            state.get("web_query")
            or state.get("retrieval_query")
            or state.get("user_query")
            or ""
        )
        if not query.strip():
            return {
                "web_results": [],
                "web_error": "No web query was produced",
                "trace": [_trace("web_search", "skipped", "empty query")],
            }
        try:
            results = service.search(query)
        except Exception as exc:
            logger.warning("External web search unavailable: %s", exc)
            return {
                "web_results": [],
                "web_error": str(exc),
                "trace": [_trace("web_search", "degraded", str(exc))],
            }
        scope = state.get("scope_result") or {}
        external_fallback = not scope.get("is_in_scope", True) or not scope.get(
            "is_knowledge_question", True
        )
        return {
            "web_results": results,
            "web_error": None,
            # External fallback answers remain caveated: Tavily is not an
            # authoritative substitute for the specialist advice AYURIP
            # normally requires for an out-of-scope or high-impact question.
            "requires_escalation": bool(state.get("requires_escalation")) or external_fallback,
            "trace": [
                _trace(
                    "web_search",
                    "completed" if results else "empty",
                    f"external results={len(results)}",
                )
            ],
        }

    return node


def _finalize_node(state: dict[str, Any]) -> dict[str, Any]:
    answer = str(state.get("draft_answer") or "").strip()
    if not answer:
        return {
            "error": "Finalization failed: no draft answer",
            "requires_escalation": True,
            "status": "error",
            "final_answer": _safe_terminal_message(
                "AYURIP could not produce an answer for this request."
            ),
            "trace": [_trace("finalize", "error", "no draft answer")],
        }

    bundle = build_evidence_bundle(
        state.get("retrieved_documents"), state.get("web_results")
    )
    try:
        citations = build_citations(
            answer=answer,
            used_source_labels=state.get("used_source_labels") or [],
            kb_sources=bundle.kb_sources,
            web_sources=bundle.web_sources,
        )
    except Exception as exc:
        logger.exception("Citation generation failed")
        citations = []
        answer += (
            "\n\n*Note: citations could not be generated for this answer. "
            "Please review the retrieved sources directly.*"
        )

    status = "completed"
    scope = state.get("scope_result") or {}
    if scope.get("requires_escalation") or state.get("requires_escalation"):
        status = "completed_with_caveat"
        if "professional review" not in answer.lower():
            answer += (
                "\n\n> **Professional review required:** This response is general "
                "information from the AYURIP knowledge base, not a legal, "
                "regulatory, patentability, infringement, or clinical decision. "
                "Consult a qualified professional for advice on your specific situation."
            )
    return {
        "final_answer": answer,
        "citations": citations,
        "status": status,
        "requires_escalation": bool(state.get("requires_escalation")),
        "trace": [_trace("finalize", "completed", f"citations={len(citations)}")],
    }


def _safe_terminal_message(reason: str) -> str:
    return (
        "AYURIP cannot provide a reliable answer right now.\n\n"
        f"**Why:** {reason}\n\n"
        "This assistant provides information and research assistance only. It does "
        "not provide legal advice or a substitute for qualified professional judgment."
    )


def _escalation_node(agent: EscalationAgent):
    def node(state: dict[str, Any]) -> dict[str, Any]:
        try:
            result = agent.run(state)
        except Exception as exc:
            logger.exception("Escalation agent failed")
            result = {
                "final_answer": _safe_terminal_message(
                    f"the assistant could not complete the request ({exc})"
                ),
                "requires_escalation": True,
                "status": "error",
                "trace": [_trace("escalation", "error", str(exc))],
            }

        answer = str(result.get("final_answer") or "").strip()
        if not answer:
            answer = _safe_terminal_message("no supported answer was produced")
        bundle = build_evidence_bundle(
            state.get("retrieved_documents"), state.get("web_results")
        )
        try:
            citations = build_citations(
                answer=answer,
                used_source_labels=[],
                kb_sources=bundle.kb_sources,
                web_sources=bundle.web_sources,
            )
        except Exception:
            logger.exception("Citation generation failed during escalation")
            citations = []
        return {**result, "final_answer": answer, "citations": citations}

    return node


def build_workflow(
    *,
    scope_agent: Any | None = None,
    retrieval_agent: Any | None = None,
    answer_agent: Any | None = None,
    verifier_agent: Any | None = None,
    escalation_agent: Any | None = None,
    web_service: WebSearchService | None = None,
    max_retries: int | None = None,
    app_settings: Settings | None = None,
):
    cfg = app_settings or settings
    max_retries = cfg.max_verification_retries if max_retries is None else max_retries

    scope_agent = scope_agent or ScopeGuardAgent(app_settings=cfg)
    retrieval_agent = retrieval_agent or RetrievalAgent(app_settings=cfg)
    answer_agent = answer_agent or AnswerAgent(app_settings=cfg)
    verifier_agent = verifier_agent or VerifierAgent(app_settings=cfg)
    escalation_agent = escalation_agent or EscalationAgent(app_settings=cfg)
    web_service = web_service or WebSearchService(cfg)

    graph = StateGraph(ConversationState)
    graph.add_node("scope_guard", _safe_agent_node(scope_agent, "scope_guard"))
    graph.add_node("retrieval", _safe_agent_node(retrieval_agent, "retrieval"))
    graph.add_node("web_search", _web_search_node(web_service))
    graph.add_node("answer", _safe_agent_node(answer_agent, "answer"))
    graph.add_node("verifier", _safe_agent_node(verifier_agent, "verifier"))
    graph.add_node("finalize", _finalize_node)
    graph.add_node("escalation", _escalation_node(escalation_agent))

    graph.add_edge(START, "scope_guard")
    graph.add_conditional_edges(
        "scope_guard",
        lambda state: route_after_scope(
            state,
            web_search_fallback=cfg.enable_web_search and cfg.web_search_fallback,
        ),
        {"retrieval": "retrieval", "web_search": "web_search", "escalation": "escalation"},
    )
    graph.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {"web_search": "web_search", "answer": "answer", "escalation": "escalation"},
    )
    graph.add_conditional_edges(
        "web_search",
        route_after_web,
        {"answer": "answer", "escalation": "escalation"},
    )
    graph.add_conditional_edges(
        "answer",
        route_after_answer,
        {"verifier": "verifier", "escalation": "escalation"},
    )
    graph.add_conditional_edges(
        "verifier",
        lambda state: route_after_verifier(state, max_retries),
        {"finalize": "finalize", "answer": "answer", "escalation": "escalation"},
    )
    graph.add_edge("finalize", END)
    graph.add_edge("escalation", END)
    return graph.compile()


class AyuripWorkflow:
    def __init__(self, compiled: Any, cfg: Settings | None = None) -> None:
        self.compiled = compiled
        self.cfg = cfg or settings

    def invoke(
        self,
        *,
        user_query: str,
        session_id: str,
        user_id: str | None = None,
        messages: list[Any] | None = None,
        retrieval_filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        initial: ConversationState = {
            "session_id": session_id,
            "user_id": user_id,
            "messages": messages or [],
            "user_query": user_query,
            "scope_result": None,
            "retrieval_query": None,
            "retrieval_filters": retrieval_filters,
            "retrieved_documents": [],
            "web_results": [],
            "context_sufficient": False,
            "needs_web": False,
            "draft_answer": None,
            "final_answer": None,
            "used_source_labels": [],
            "citations": [],
            "verification_result": None,
            "retry_count": 0,
            "requires_escalation": False,
            "error": None,
            "status": "running",
            "trace": [],
        }
        try:
            result = self.compiled.invoke(
                initial,
                config={"recursion_limit": max(30, 12 + 2 * self.cfg.max_verification_retries)},
            )
        except Exception as exc:
            logger.exception("LangGraph execution failed")
            return {
                **initial,
                "error": f"Workflow execution failed: {exc}",
                "status": "error",
                "requires_escalation": True,
                "final_answer": _safe_terminal_message(
                    "the workflow could not complete"
                ),
                "citations": [],
                "trace": [_trace("workflow", "error", str(exc))],
            }

        if not result.get("final_answer"):
            result["final_answer"] = _safe_terminal_message(
                result.get("error") or "the workflow ended without an answer"
            )
            result["status"] = result.get("status") or "error"
            result["requires_escalation"] = True
        result.setdefault("citations", [])
        result.setdefault("retry_count", 0)
        result.setdefault("trace", [])
        result.setdefault("web_results", [])
        result.setdefault("retrieved_documents", [])
        return result


@lru_cache(maxsize=1)
def get_workflow() -> AyuripWorkflow:
    return AyuripWorkflow(build_workflow())


def run_ayurip(
    user_query: str,
    *,
    session_id: str,
    user_id: str | None = None,
    messages: list[Any] | None = None,
    retrieval_filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return get_workflow().invoke(
        user_query=user_query,
        session_id=session_id,
        user_id=user_id,
        messages=messages,
        retrieval_filters=retrieval_filters,
    )
