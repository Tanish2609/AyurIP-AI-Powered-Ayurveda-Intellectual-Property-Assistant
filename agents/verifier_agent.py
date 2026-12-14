"""Answer verification, citation checking and bounded revision control."""
from __future__ import annotations

import re
from typing import Any

from agents.base import BaseAgent, build_evidence_bundle
from agents.schemas import VerificationResult

_LABEL_RE = re.compile(r"\[(KB\d+|WEB\d+)\]", re.IGNORECASE)
_REFUSAL_MARKERS = (
    "insufficient",
    "not enough information",
    "not enough evidence",
    "knowledge base does not",
    "cannot determine",
    "cannot answer",
    "no relevant information",
    "unable to answer",
)


class VerifierAgent(BaseAgent):
    name = "verifier"

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        answer = str(state.get("draft_answer") or "").strip()
        if not answer:
            result = VerificationResult(
                is_valid=False,
                needs_revision=True,
                issues=["No draft answer was produced."],
                recommended_action="escalate",
            )
            return {
                "verification_result": result.model_dump(),
                "retry_count": int(state.get("retry_count", 0)) + 1,
                "trace": [self.trace("failed", "no draft answer")],
            }

        bundle = build_evidence_bundle(
            state.get("retrieved_documents"), state.get("web_results")
        )
        prompt = self.prompt(
            "verifier",
            query=str(state.get("user_query") or ""),
            evidence=bundle.text,
            answer=answer,
        )
        try:
            llm_result = self.call_structured(
                VerificationResult,
                prompt,
                "Verify the answer and return the JSON object now.",
            )
            assert isinstance(llm_result, VerificationResult)
        except Exception as exc:
            self.logger.error("Verifier LLM failed: %s", exc)
            # Fail closed: an unverified answer is not returned as valid.
            llm_result = VerificationResult(
                is_valid=False,
                needs_revision=True,
                issues=[f"Automated verification could not run: {exc}"],
                recommended_action="escalate",
            )

        labels_in_answer = set(label.upper() for label in _LABEL_RE.findall(answer))
        known_labels = set(bundle.labels())
        unknown_labels = sorted(labels_in_answer - known_labels)
        unknown_used = sorted(
            set(str(label).upper() for label in state.get("used_source_labels") or [])
            - known_labels
        )
        issues = list(llm_result.issues)
        citation_issues = list(llm_result.citation_issues)

        if unknown_labels:
            citation_issues.append(
                "Answer cites labels that do not exist in the retrieved evidence: "
                + ", ".join(unknown_labels)
            )
        if unknown_used:
            citation_issues.append(
                "Answer reported source labels that were not retrieved: "
                + ", ".join(unknown_used)
            )
        if not labels_in_answer and not self._is_insufficient_answer(answer):
            citation_issues.append("Answer contains factual content but no citations.")

        is_valid = llm_result.is_valid and not unknown_labels and not unknown_used
        if citation_issues and not self._is_insufficient_answer(answer):
            is_valid = False
        if llm_result.recommended_action == "escalate":
            is_valid = False

        needs_revision = not is_valid
        result = VerificationResult(
            is_valid=is_valid,
            needs_revision=needs_revision,
            issues=_dedupe(issues),
            unsupported_claims=_dedupe(llm_result.unsupported_claims),
            citation_issues=_dedupe(citation_issues),
            recommended_action="pass" if is_valid else llm_result.recommended_action,
        )
        retry_count = int(state.get("retry_count", 0))
        if not is_valid:
            retry_count += 1

        self.logger.info(
            "Verification valid=%s issues=%s retries=%s",
            result.is_valid,
            len(result.issues),
            retry_count,
        )
        return {
            "verification_result": result.model_dump(),
            "retry_count": retry_count,
            "trace": [
                self.trace(
                    "completed" if result.is_valid else "failed",
                    f"valid={result.is_valid} issues={len(result.issues)} "
                    f"retry={retry_count}",
                )
            ],
        }

    @staticmethod
    def _is_insufficient_answer(answer: str) -> bool:
        lowered = answer.lower()
        return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out
