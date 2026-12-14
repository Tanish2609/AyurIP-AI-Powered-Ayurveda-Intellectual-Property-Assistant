from __future__ import annotations

from types import SimpleNamespace

import pytest

from agents.answer_agent import AnswerAgent
from agents.base import build_evidence_bundle
from agents.escalation_agent import EscalationAgent
from agents.retrieval_agent import RetrievalAgent
from agents.schemas import (
    AnswerDraft,
    RetrievalAssessment,
    RetrievalQuery,
    ScopeDecision,
    VerificationResult,
)
from agents.scope_guard import ScopeGuardAgent
from agents.verifier_agent import VerifierAgent
from retrieval.models import RetrievalUnavailableError

DOC = {
    "chunk_id": "c1",
    "text": "Ashwagandha is described in the ingested Ayurvedic reference document.",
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
        "is_verified": False,
    },
}


class FakeStructuredLLM:
    def __init__(self, responses: dict[type, object]):
        self.responses = responses
        self._schema = None
        self.calls: list = []

    def with_structured_output(self, schema, method=None):  # noqa: ARG002
        self._schema = schema
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if self._schema not in self.responses:
            raise AssertionError(f"No fake response for {self._schema}")
        response = self.responses[self._schema]
        if isinstance(response, Exception):
            raise response
        return response


class FakeTextLLM:
    def __init__(self, text: str):
        self.text = text

    def invoke(self, messages):  # noqa: ARG002
        return SimpleNamespace(content=self.text)


def test_scope_guard_returns_structured_decision():
    decision = ScopeDecision(
        is_in_scope=True,
        requires_escalation=False,
        wants_external_search=False,
        risk_level="low",
        reason="Ayurveda knowledge question",
    )
    agent = ScopeGuardAgent(llm=FakeStructuredLLM({ScopeDecision: decision}))
    out = agent.run({"user_query": "What is Ashwagandha?", "messages": []})
    assert out["scope_result"]["is_in_scope"] is True
    assert out["requires_escalation"] is False
    assert out["trace"][0]["agent"] == "scope_guard"


def test_scope_guard_marks_out_of_scope():
    decision = ScopeDecision(
        is_in_scope=False,
        is_knowledge_question=False,
        requires_escalation=False,
        reason="Unrelated request",
    )
    agent = ScopeGuardAgent(llm=FakeStructuredLLM({ScopeDecision: decision}))
    out = agent.run({"user_query": "Write a football report", "messages": []})
    assert out["scope_result"]["is_in_scope"] is False


class FakeRetriever:
    def __init__(self, documents=None, exc: Exception | None = None):
        self.documents = documents or []
        self.exc = exc
        self.calls = []

    def retrieve(self, query, *, top_k=None, filters=None):
        self.calls.append((query, top_k, filters))
        if self.exc:
            raise self.exc
        return self.documents


def test_retrieval_agent_uses_unified_pipeline():
    llm = FakeStructuredLLM(
        {
            RetrievalQuery: RetrievalQuery(search_query="Ashwagandha Ayurveda", reason="expand"),
            RetrievalAssessment: RetrievalAssessment(
                context_sufficient=True,
                needs_external_search=False,
                reason="Evidence directly addresses the question",
            ),
        }
    )
    retriever = FakeRetriever([DOC])
    agent = RetrievalAgent(llm=llm, retriever=retriever)
    out = agent.run(
        {
            "user_query": "What is Ashwagandha?",
            "messages": [],
            "scope_result": {"wants_external_search": False},
        }
    )
    assert retriever.calls[0][0] == "Ashwagandha Ayurveda"
    assert len(out["retrieved_documents"]) == 1
    assert out["context_sufficient"] is True
    assert out["needs_web"] is False


def test_retrieval_agent_requests_web_when_empty():
    llm = FakeStructuredLLM(
        {RetrievalQuery: RetrievalQuery(search_query="query", reason="")}
    )
    agent = RetrievalAgent(llm=llm, retriever=FakeRetriever([]))
    out = agent.run(
        {"user_query": "query", "messages": [], "scope_result": {"wants_external_search": False}}
    )
    assert out["context_sufficient"] is False
    assert out["needs_web"] is True
    assert out["web_query"] == "query"


def test_retrieval_agent_surfaces_pinecone_failure():
    llm = FakeStructuredLLM(
        {RetrievalQuery: RetrievalQuery(search_query="query", reason="")}
    )
    agent = RetrievalAgent(
        llm=llm, retriever=FakeRetriever(exc=RetrievalUnavailableError("Pinecone down"))
    )
    out = agent.run({"user_query": "query", "messages": [], "scope_result": {}})
    assert "Pinecone down" in out["error"]
    assert out["retrieved_documents"] == []
    assert out["trace"][-1]["status"] == "error"


def test_retrieval_agent_falls_back_when_query_rewrite_fails():
    llm = FakeStructuredLLM({RetrievalQuery: RuntimeError("rewrite down")})
    agent = RetrievalAgent(llm=llm, retriever=FakeRetriever([DOC]))
    out = agent.run(
        {"user_query": "original query", "messages": [], "scope_result": {}}
    )
    # Assessment also fails, so the conservative fallback marks the retrieved
    # docs sufficient rather than skipping a usable answer.
    assert out["retrieval_query"] == "original query"
    assert out["context_sufficient"] is True
    assert any(item["status"] == "degraded" for item in out["trace"])


def test_answer_agent_returns_grounded_draft():
    draft = AnswerDraft(
        answer="The reference states Ashwagandha is documented [KB1].",
        used_source_labels=["KB1"],
        limitations="",
        confidence="medium",
    )
    agent = AnswerAgent(llm=FakeStructuredLLM({AnswerDraft: draft}))
    out = agent.run(
        {
            "user_query": "What is Ashwagandha?",
            "messages": [],
            "retrieved_documents": [DOC],
            "web_results": [],
        }
    )
    assert "[KB1]" in out["draft_answer"]
    assert out["used_source_labels"] == ["KB1"]


def test_answer_agent_flags_unknown_labels_but_does_not_invent_support():
    draft = AnswerDraft(
        answer="Unsupported claim [KB9].",
        used_source_labels=["KB9"],
        confidence="low",
    )
    agent = AnswerAgent(llm=FakeStructuredLLM({AnswerDraft: draft}))
    out = agent.run(
        {
            "user_query": "q",
            "messages": [],
            "retrieved_documents": [DOC],
            "web_results": [],
        }
    )
    assert out["trace"][0]["unknown_labels"] == ["KB9"]


def test_answer_agent_requires_evidence():
    agent = AnswerAgent(llm=FakeStructuredLLM({}))
    with pytest.raises(ValueError, match="without any retrieved evidence"):
        agent.run(
            {"user_query": "q", "messages": [], "retrieved_documents": [], "web_results": []}
        )


def _valid_result() -> VerificationResult:
    return VerificationResult(
        is_valid=True,
        needs_revision=False,
        issues=[],
        recommended_action="pass",
    )


def test_verifier_accepts_supported_cited_answer():
    agent = VerifierAgent(llm=FakeStructuredLLM({VerificationResult: _valid_result()}))
    out = agent.run(
        {
            "user_query": "q",
            "draft_answer": "Documented fact [KB1].",
            "used_source_labels": ["KB1"],
            "retrieved_documents": [DOC],
            "web_results": [],
            "retry_count": 0,
        }
    )
    assert out["verification_result"]["is_valid"] is True
    assert out["retry_count"] == 0


def test_verifier_rejects_unknown_citation():
    agent = VerifierAgent(llm=FakeStructuredLLM({VerificationResult: _valid_result()}))
    out = agent.run(
        {
            "user_query": "q",
            "draft_answer": "Unsupported fact [KB9].",
            "used_source_labels": ["KB9"],
            "retrieved_documents": [DOC],
            "web_results": [],
            "retry_count": 0,
        }
    )
    assert out["verification_result"]["is_valid"] is False
    assert out["verification_result"]["citation_issues"]
    assert out["retry_count"] == 1


def test_verifier_rejects_uncited_factual_answer():
    agent = VerifierAgent(llm=FakeStructuredLLM({VerificationResult: _valid_result()}))
    out = agent.run(
        {
            "user_query": "q",
            "draft_answer": "A factual claim without a citation.",
            "used_source_labels": [],
            "retrieved_documents": [DOC],
            "web_results": [],
            "retry_count": 0,
        }
    )
    assert out["verification_result"]["is_valid"] is False
    assert "no citations" in " ".join(out["verification_result"]["citation_issues"])


def test_verifier_allows_insufficient_answer_without_citations():
    agent = VerifierAgent(llm=FakeStructuredLLM({VerificationResult: _valid_result()}))
    out = agent.run(
        {
            "user_query": "q",
            "draft_answer": "The knowledge base does not contain enough information.",
            "used_source_labels": [],
            "retrieved_documents": [DOC],
            "web_results": [],
            "retry_count": 0,
        }
    )
    assert out["verification_result"]["is_valid"] is True


def test_verifier_fails_closed_on_llm_error():
    agent = VerifierAgent(
        llm=FakeStructuredLLM({VerificationResult: RuntimeError("verifier down")})
    )
    out = agent.run(
        {
            "user_query": "q",
            "draft_answer": "Claim [KB1].",
            "used_source_labels": ["KB1"],
            "retrieved_documents": [DOC],
            "web_results": [],
            "retry_count": 0,
        }
    )
    assert out["verification_result"]["is_valid"] is False
    assert out["verification_result"]["recommended_action"] == "escalate"


def test_escalation_agent_uses_safe_template_without_llm(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    agent = EscalationAgent()
    out = agent.run(
        {
            "user_query": "Is my formulation patentable?",
            "scope_result": {"is_in_scope": True, "requires_escalation": True, "reason": "legal"},
            "retrieved_documents": [],
            "web_results": [],
        }
    )
    assert out["requires_escalation"] is True
    assert "definitive answer" in out["final_answer"]
    assert "professional" in out["final_answer"]


def test_escalation_agent_uses_llm_message_when_available():
    agent = EscalationAgent(
        llm=FakeTextLLM(
            "AYURIP cannot answer this reliably. Please consult a qualified IP professional."
        )
    )
    out = agent.run(
        {
            "user_query": "q",
            "scope_result": {"is_in_scope": False, "reason": "outside scope"},
            "retrieved_documents": [],
            "web_results": [],
        }
    )
    assert "qualified IP professional" in out["final_answer"]
    assert out["status"] == "escalated"


def test_evidence_bundle_separates_internal_and_external():
    bundle = build_evidence_bundle(
        [DOC],
        [
            {
                "title": "External page",
                "url": "https://example.test/page",
                "content": "External content",
                "published_date": "2026-01-01",
            }
        ],
    )
    assert set(bundle.labels()) == {"KB1", "WEB1"}
    assert "EXTERNAL WEB RESULT" in bundle.text
    assert "KB1" in bundle.text
