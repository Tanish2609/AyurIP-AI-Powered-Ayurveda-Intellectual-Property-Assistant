"""Escalation for out-of-scope, unsupported or high-impact questions.

This agent never invents an answer or a legal conclusion. If the LLM is
available it writes a tailored explanation from the supplied reason; otherwise
a deterministic safe response is returned.
"""
from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, build_evidence_bundle


class EscalationAgent(BaseAgent):
    name = "escalation"

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query") or "").strip()
        reason = self._reason(state)
        bundle = build_evidence_bundle(
            (state.get("retrieved_documents") or [])[:3], state.get("web_results") or []
        )
        evidence_summary = bundle.text if bundle.labels() else "(no usable evidence retrieved)"
        fallback = self._fallback(reason)
        try:
            message = self.call_text(
                self.prompt(
                    "escalation",
                    query=query,
                    reason=reason,
                    evidence_summary=evidence_summary,
                ),
                "Write the escalation message now.",
            )
            message = message.strip()
            if not message or len(message) < 20:
                raise ValueError("Escalation response was too short")
        except Exception as exc:
            self.logger.warning("Escalation LLM unavailable, using safe template: %s", exc)
            message = fallback

        status = "error" if state.get("error") else "escalated"
        return {
            "final_answer": message,
            "requires_escalation": True,
            "status": status,
            "escalation_reason": reason,
            "trace": [self.trace("completed", reason[:240])],
        }

    @staticmethod
    def _reason(state: dict[str, Any]) -> str:
        if state.get("error"):
            return f"System limitation: {state['error']}"
        scope = state.get("scope_result") or {}
        if scope and not scope.get("is_in_scope", True):
            return f"Outside AYURIP's scope: {scope.get('reason', 'unsupported request')}"
        if scope.get("requires_escalation"):
            return (
                "This is a high-impact question that may require professional judgment. "
                f"{scope.get('reason', '')}"
            ).strip()
        verification = state.get("verification_result") or {}
        if verification and not verification.get("is_valid", True):
            issues = verification.get("issues") or verification.get("citation_issues") or []
            detail = "; ".join(str(item) for item in issues[:4])
            return (
                "The draft answer could not be verified against the retrieved evidence"
                + (f": {detail}" if detail else ".")
            )
        if not state.get("context_sufficient"):
            return "The internal knowledge base does not contain sufficient evidence to answer reliably."
        return "AYURIP cannot provide a reliable, fully supported answer to this question."

    @staticmethod
    def _fallback(reason: str) -> str:
        return (
            "AYURIP cannot provide a definitive answer to this request.\n\n"
            f"**Why:** {reason}\n\n"
            "This assistant provides information and research assistance from its curated "
            "knowledge base. It does not provide legal advice, a patentability or "
            "infringement opinion, or a substitute for qualified professional judgment.\n\n"
            "**Suggested next steps:** refine the question to a documented Ayurveda or "
            "general IP-awareness topic, add relevant source documents to the knowledge "
            "base, or consult a qualified Ayurvedic practitioner, IP attorney, or "
            "regulatory professional for a decision specific to your situation."
        )
