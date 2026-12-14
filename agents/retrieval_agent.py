"""Hybrid knowledge-base retrieval and evidence sufficiency assessment."""
from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, build_evidence_bundle, format_history
from agents.schemas import RetrievalAssessment, RetrievalQuery
from retrieval.models import RetrievalError
from retrieval.retriever import get_retrieval_pipeline


class RetrievalAgent(BaseAgent):
    name = "retrieval"

    def __init__(self, *, retriever: Any | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._retriever = retriever

    @property
    def retriever(self) -> Any:
        if self._retriever is None:
            self._retriever = get_retrieval_pipeline()
        return self._retriever

    def _search_query(self, state: dict[str, Any], history: str) -> tuple[str, dict[str, Any]]:
        original = str(state.get("user_query") or "").strip()
        try:
            plan = self.call_structured(
                RetrievalQuery,
                self.prompt("retrieval_query", history=history, query=original),
                "Return the retrieval query JSON now.",
            )
            assert isinstance(plan, RetrievalQuery)
            query = plan.search_query.strip() or original
            return query, self.trace("completed", f"query rewritten: {plan.reason[:160]}")
        except Exception as exc:
            # Query rewriting is an optimisation, not a hard dependency.
            self.logger.warning("Query rewrite failed, using original query: %s", exc)
            return original, self.trace("degraded", f"query rewrite unavailable: {exc}")

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query") or "").strip()
        scope_result = state.get("scope_result") or {}
        history = format_history(state.get("messages"))
        search_query, rewrite_trace = self._search_query(state, history)

        try:
            documents = self.retriever.retrieve(
                search_query,
                top_k=self.settings.retrieval_top_k,
                filters=state.get("retrieval_filters"),
            )
        except RetrievalError as exc:
            self.logger.error("Knowledge-base retrieval failed: %s", exc)
            return {
                "retrieval_query": search_query,
                "retrieved_documents": [],
                "context_sufficient": False,
                "needs_web": False,
                "error": f"Knowledge-base retrieval is unavailable: {exc}",
                "trace": [
                    rewrite_trace,
                    self.trace("error", f"retrieval unavailable: {exc}"),
                ],
            }
        except Exception as exc:
            self.logger.exception("Unexpected retrieval failure")
            return {
                "retrieval_query": search_query,
                "retrieved_documents": [],
                "context_sufficient": False,
                "needs_web": False,
                "error": f"Knowledge-base retrieval failed: {exc}",
                "trace": [rewrite_trace, self.trace("error", f"retrieval failed: {exc}")],
            }

        if not documents:
            web_allowed = self.settings.enable_web_search
            return {
                "retrieval_query": search_query,
                "retrieved_documents": [],
                "context_sufficient": False,
                "needs_web": web_allowed,
                "web_query": search_query,
                "trace": [
                    rewrite_trace,
                    self.trace("completed", "no knowledge-base chunks retrieved"),
                ],
            }

        bundle = build_evidence_bundle(documents[:6], [])
        assessment: RetrievalAssessment | None = None
        assessment_trace: dict[str, Any]
        try:
            result = self.call_structured(
                RetrievalAssessment,
                self.prompt("retrieval", query=query, evidence=bundle.text),
                "Assess the evidence and return the JSON object now.",
            )
            assert isinstance(result, RetrievalAssessment)
            assessment = result
            assessment_trace = self.trace(
                "completed",
                f"sufficient={result.context_sufficient}: {result.reason[:160]}",
            )
        except Exception as exc:
            self.logger.warning("Evidence assessment failed, using conservative fallback: %s", exc)
            assessment_trace = self.trace("degraded", f"assessment unavailable: {exc}")

        context_sufficient = assessment.context_sufficient if assessment else bool(documents)
        explicit_external = bool(scope_result.get("wants_external_search"))
        assessment_external = bool(assessment and assessment.needs_external_search)
        web_allowed = self.settings.enable_web_search
        needs_web = web_allowed and (explicit_external or assessment_external or not context_sufficient)
        if self.settings.web_search_trigger == "insufficient_only" and context_sufficient and not explicit_external:
            needs_web = False

        web_query = (assessment.web_query if assessment and assessment.web_query else "") or search_query
        return {
            "retrieval_query": search_query,
            "retrieved_documents": documents,
            "context_sufficient": context_sufficient,
            "needs_web": needs_web,
            "web_query": web_query,
            "trace": [
                rewrite_trace,
                self.trace("completed", f"retrieved {len(documents)} chunks"),
                assessment_trace,
            ],
        }
