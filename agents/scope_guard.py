"""Scope classification. This agent never answers the question."""
from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, format_history
from agents.schemas import ScopeDecision


class ScopeGuardAgent(BaseAgent):
    name = "scope_guard"

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query") or "").strip()
        if not query:
            raise ValueError("ScopeGuardAgent received an empty query")
        history = format_history(state.get("messages"))
        prompt = self.prompt("scope_guard", history=history, query=query)
        decision = self.call_structured(
            ScopeDecision,
            prompt,
            "Classify the request and return the JSON object now.",
        )
        assert isinstance(decision, ScopeDecision)
        self.logger.info(
            "Scope decision in_scope=%s escalation=%s external=%s",
            decision.is_in_scope,
            decision.requires_escalation,
            decision.wants_external_search,
        )
        return {
            "scope_result": decision.model_dump(),
            "requires_escalation": decision.requires_escalation,
            "trace": [
                self.trace(
                    "completed",
                    f"in_scope={decision.is_in_scope} risk={decision.risk_level}",
                    is_in_scope=decision.is_in_scope,
                    requires_escalation=decision.requires_escalation,
                )
            ],
        }
