"""Evidence-grounded answer generation."""
from __future__ import annotations

from typing import Any

from agents.base import BaseAgent, build_evidence_bundle, format_history
from agents.schemas import AnswerDraft


class AnswerAgent(BaseAgent):
    name = "answer"

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("user_query") or "").strip()
        bundle = build_evidence_bundle(
            state.get("retrieved_documents"), state.get("web_results")
        )
        if not bundle.labels():
            raise ValueError("AnswerAgent was called without any retrieved evidence")

        system_prompt = self.prompt(
            "answer",
            query=query,
            history=format_history(state.get("messages")),
            evidence=bundle.text,
        )
        verification = state.get("verification_result") or {}
        if verification:
            notes = verification.get("issues") or []
            citation_notes = verification.get("citation_issues") or []
            system_prompt += (
                "\n\nREVISION REQUIRED. Your previous draft failed verification.\n"
                f"Issues: {notes}\nCitation issues: {citation_notes}\n"
                "Fix every issue. Remove unsupported claims rather than inventing support. "
                "If the evidence cannot support the answer, say so explicitly."
            )

        draft = self.call_structured(
            AnswerDraft,
            system_prompt,
            "Write the grounded answer and return the JSON object now.",
        )
        assert isinstance(draft, AnswerDraft)
        if not draft.answer.strip():
            raise ValueError("The model returned an empty answer")

        unknown = sorted(set(draft.used_source_labels) - set(bundle.labels()))
        if unknown:
            self.logger.warning("Answer cited unknown labels: %s", unknown)

        return {
            "draft_answer": draft.answer.strip(),
            "used_source_labels": draft.used_source_labels,
            "limitations": draft.limitations,
            "confidence": draft.confidence,
            "trace": [
                self.trace(
                    "completed",
                    f"draft generated; confidence={draft.confidence}; "
                    f"labels={draft.used_source_labels}",
                    unknown_labels=unknown,
                )
            ],
        }
