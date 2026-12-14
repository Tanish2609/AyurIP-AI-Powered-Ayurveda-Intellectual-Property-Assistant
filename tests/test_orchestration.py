from __future__ import annotations

import pytest

from agents.schemas import VerificationResult
from orchestrator.graph import AyuripWorkflow, build_workflow

DOC = {
    "chunk_id": "c1",
    "text": "Ashwagandha is documented in the ingested reference source.",
    "source_id": "s1",
    "source_name": "reference.md",
    "page_number": 2,
    "retrieval_rank": 1,
    "rerank_score": 0.8,
    "metadata": {
        "chunk_id": "c1",
        "source_id": "s1",
        "source_name": "reference.md",
        "page_number": 2,
    },
}

WEB = {
    "source_type": "external",
    "title": "External page",
    "url": "https://example.test/page",
    "content": "External web content about the topic.",
    "published_date": "2026-01-01",
}


def entry(agent: str, status: str = "completed") -> dict:
    return {"agent": agent, "status": status, "detail": "", "at": "2026-01-01T00:00:00Z"}


class FakeAgent:
    def __init__(self, name: str, fn):
        self.name = name
        self.fn = fn
        self.calls = 0

    def run(self, state):
        self.calls += 1
        return self.fn(state)


class FakeWeb:
    def __init__(self, results=None, exc: Exception | None = None):
        self.results = results or []
        self.exc = exc
        self.calls = []

    def search(self, query, max_results=None):  # noqa: ARG002
        self.calls.append(query)
        if self.exc:
            raise self.exc
        return self.results


def scope_agent(*, in_scope=True, requires=False, wants=False):
    return FakeAgent(
        "scope_guard",
        lambda state: {
            "scope_result": {
                "is_in_scope": in_scope,
                "is_knowledge_question": True,
                "requires_escalation": requires,
                "wants_external_search": wants,
                "risk_level": "high" if requires else "low",
                "reason": "test decision",
            },
            "requires_escalation": requires,
            "trace": [entry("scope_guard")],
        },
    )


def retrieval_agent(*, docs=None, sufficient=True, needs_web=False):
    return FakeAgent(
        "retrieval",
        lambda state: {
            "retrieved_documents": docs or [],
            "context_sufficient": sufficient,
            "needs_web": needs_web,
            "web_query": "web query",
            "retrieval_query": "kb query",
            "trace": [entry("retrieval")],
        },
    )


def answer_agent(*, answer="Documented answer [KB1].", labels=None):
    return FakeAgent(
        "answer",
        lambda state: {
            "draft_answer": answer,
            "used_source_labels": labels if labels is not None else ["KB1"],
            "confidence": "medium",
            "trace": [entry("answer")],
        },
    )


def verifier_valid():
    return FakeAgent(
        "verifier",
        lambda state: {
            "verification_result": VerificationResult(
                is_valid=True, needs_revision=False, recommended_action="pass"
            ).model_dump(),
            "retry_count": state.get("retry_count", 0),
            "trace": [entry("verifier")],
        },
    )


def verifier_fails_first():
    def run(state):
        attempt = state.get("retry_count", 0) + 1
        valid = attempt >= 2
        return {
            "verification_result": VerificationResult(
                is_valid=valid,
                needs_revision=not valid,
                issues=[] if valid else ["unsupported claim"],
                recommended_action="pass" if valid else "revise",
            ).model_dump(),
            "retry_count": state.get("retry_count", 0) if valid else attempt,
            "trace": [entry("verifier", "completed" if valid else "failed")],
        }

    return FakeAgent("verifier", run)


def verifier_always_fails():
    def run(state):
        attempt = state.get("retry_count", 0) + 1
        return {
            "verification_result": VerificationResult(
                is_valid=False,
                needs_revision=True,
                issues=["unsupported claim"],
                recommended_action="revise",
            ).model_dump(),
            "retry_count": attempt,
            "trace": [entry("verifier", "failed")],
        }

    return FakeAgent("verifier", run)


def escalation_agent():
    return FakeAgent(
        "escalation",
        lambda state: {
            "final_answer": "AYURIP cannot answer this reliably. Consult a professional.",
            "requires_escalation": True,
            "status": "escalated",
            "trace": [entry("escalation")],
        },
    )


def run_workflow(**overrides):
    agents = {
        "scope_agent": overrides.pop("scope_agent", scope_agent()),
        "retrieval_agent": overrides.pop(
            "retrieval_agent", retrieval_agent(docs=[DOC])
        ),
        "answer_agent": overrides.pop("answer_agent", answer_agent()),
        "verifier_agent": overrides.pop("verifier_agent", verifier_valid()),
        "escalation_agent": overrides.pop("escalation_agent", escalation_agent()),
        "web_service": overrides.pop("web_service", FakeWeb()),
        "max_retries": overrides.pop("max_retries", 2),
    }
    workflow = AyuripWorkflow(build_workflow(**agents))
    return workflow.invoke(
        user_query="What is Ashwagandha?",
        session_id="sess-1",
        messages=[],
        **overrides,
    )


def test_in_scope_sufficient_kb_flow_completes_with_citation():
    answer = answer_agent()
    result = run_workflow(answer_agent=answer)
    assert result["status"] == "completed"
    assert result["requires_escalation"] is False
    assert "[KB1]" in result["final_answer"]
    assert result["citations"][0]["source_type"] == "internal"
    assert result["citations"][0]["page_number"] == 2
    assert answer.calls == 1


def test_out_of_scope_routes_to_escalation():
    result = run_workflow(scope_agent=scope_agent(in_scope=False))
    assert result["status"] == "escalated"
    assert result["requires_escalation"] is True
    assert "professional" in result["final_answer"]
    assert result["retrieved_documents"] == []


def test_out_of_scope_question_uses_tavily_fallback_when_available():
    web = FakeWeb([WEB])
    result = run_workflow(
        scope_agent=scope_agent(in_scope=False),
        answer_agent=answer_agent(answer="External context [WEB1].", labels=["WEB1"]),
        web_service=web,
    )
    assert web.calls == ["What is Ashwagandha?"]
    assert result["status"] == "completed_with_caveat"
    assert result["requires_escalation"] is True
    assert result["citations"][0]["source_type"] == "external"


def test_insufficient_evidence_uses_tavily_and_labels_external_source():
    web = FakeWeb([WEB])
    result = run_workflow(
        retrieval_agent=retrieval_agent(docs=[], sufficient=False, needs_web=True),
        answer_agent=answer_agent(answer="Broad context [WEB1].", labels=["WEB1"]),
        web_service=web,
    )
    assert web.calls == ["web query"]
    assert result["status"] == "completed"
    assert result["web_results"][0]["url"] == WEB["url"]
    assert result["citations"][0]["source_type"] == "external"
    assert result["citations"][0]["url"] == WEB["url"]


def test_tavily_failure_with_insufficient_evidence_escalates():
    result = run_workflow(
        retrieval_agent=retrieval_agent(docs=[], sufficient=False, needs_web=True),
        web_service=FakeWeb(exc=RuntimeError("tavily unavailable")),
    )
    assert result["status"] == "escalated"
    assert result["requires_escalation"] is True


def test_tavily_failure_does_not_break_sufficient_internal_answer():
    result = run_workflow(
        retrieval_agent=retrieval_agent(docs=[DOC], sufficient=True, needs_web=True),
        web_service=FakeWeb(exc=RuntimeError("tavily unavailable")),
    )
    assert result["status"] == "completed"
    assert "[KB1]" in result["final_answer"]
    assert result["citations"][0]["source_type"] == "internal"


def test_verification_retry_revises_then_passes():
    answer = answer_agent()
    result = run_workflow(verifier_agent=verifier_fails_first(), answer_agent=answer)
    assert result["status"] == "completed"
    assert answer.calls == 2
    assert result["retry_count"] == 1


def test_retry_limit_escalates():
    answer = answer_agent()
    result = run_workflow(
        verifier_agent=verifier_always_fails(),
        answer_agent=answer,
        max_retries=2,
    )
    assert result["status"] == "escalated"
    # Initial draft plus MAX_VERIFICATION_RETRIES revisions.
    assert answer.calls == 3
    assert result["retry_count"] == 3


def test_answer_failure_escalates_predictably():
    def boom(state):
        raise RuntimeError("answer provider failed")

    result = run_workflow(answer_agent=FakeAgent("answer", boom))
    assert result["status"] == "escalated"
    assert result["error"]
    assert result["final_answer"]


def test_high_impact_answer_gets_professional_review_caveat():
    result = run_workflow(scope_agent=scope_agent(in_scope=True, requires=True))
    assert result["status"] == "completed_with_caveat"
    assert "Professional review required" in result["final_answer"]


def test_trace_records_agent_sequence_and_web_usage():
    result = run_workflow(
        retrieval_agent=retrieval_agent(docs=[], sufficient=False, needs_web=True),
        answer_agent=answer_agent(answer="External [WEB1].", labels=["WEB1"]),
        web_service=FakeWeb([WEB]),
    )
    agents = [item["agent"] for item in result["trace"]]
    assert agents[0] == "scope_guard"
    assert "retrieval" in agents
    assert "web_search" in agents
    assert "verifier" in agents
    assert "finalize" in agents
