from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app
from services import chat_service
from storage.db import SessionLocal
from storage.models import Answer, Citation, Message, Session, TurnLog


def test_root_serves_browser_interface():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "AYURIP" in response.text
    assert "/assets/app.js" in response.text


class FakeWorkflow:
    def __init__(self, result=None):
        self.result = result or {}
        self.calls: list[dict] = []

    def invoke(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "final_answer": "Ashwagandha is documented in the source [KB1].",
            "status": "completed",
            "requires_escalation": False,
            "verification_result": {
                "is_valid": True,
                "needs_revision": False,
                "issues": [],
                "citation_issues": [],
                "recommended_action": "pass",
            },
            "retry_count": 0,
            "citations": [
                {
                    "label": "KB1",
                    "source_type": "internal",
                    "source_id": "s1",
                    "source_name": "reference.md",
                    "page_number": 2,
                    "url": None,
                    "quoted_text": "Ashwagandha is documented in the ingested source.",
                    "metadata": {"chunk_id": "c1"},
                }
            ],
            "scope_result": {
                "is_in_scope": True,
                "requires_escalation": False,
                "reason": "Ayurveda question",
            },
            "retrieved_documents": [{"chunk_id": "c1"}],
            "web_results": [],
            "trace": [
                {"agent": "scope_guard", "status": "completed", "detail": ""},
                {"agent": "retrieval", "status": "completed", "detail": ""},
                {"agent": "finalize", "status": "completed", "detail": ""},
            ],
            "error": None,
            **self.result,
        }


def test_session_and_message_persistence():
    workflow = FakeWorkflow()
    with SessionLocal() as db:
        response = chat_service.handle_chat(
            db, message="What is Ashwagandha?", workflow=workflow
        )
        session_id = response["session_id"]
        assert response["status"] == "completed"
        assert response["citations"][0]["source_type"] == "internal"
        assert response["verification"]["is_valid"] is True

    with SessionLocal() as db:
        session = db.get(Session, session_id)
        assert session is not None
        messages = db.query(Message).filter(Message.session_id == session_id).all()
        assert [m.role for m in messages] == ["user", "assistant"]
        answer = db.query(Answer).filter(Answer.message_id == messages[1].id).one()
        assert answer.verification_status == "valid"
        citations = db.query(Citation).filter(Citation.answer_id == answer.id).all()
        assert len(citations) == 1
        assert citations[0].source_name == "reference.md"
        assert citations[0].citation_metadata["label"] == "KB1"
        logs = db.query(TurnLog).filter(TurnLog.session_id == session_id).all()
        assert len(logs) == 1
        assert logs[0].final_status == "completed"
        assert logs[0].retrieved_chunk_ids == ["c1"]


def test_continues_existing_session_with_history():
    workflow = FakeWorkflow()
    with SessionLocal() as db:
        first = chat_service.handle_chat(db, message="First question", workflow=workflow)
    with SessionLocal() as db:
        second = chat_service.handle_chat(
            db,
            message="Follow-up question",
            session_id=first["session_id"],
            workflow=workflow,
        )
    assert second["session_id"] == first["session_id"]
    assert len(workflow.calls) == 2
    assert workflow.calls[1]["messages"]
    with SessionLocal() as db:
        detail = chat_service.get_session_detail(db, first["session_id"])
        assert len(detail["messages"]) == 4


def test_missing_session_raises():
    with SessionLocal() as db:
        try:
            chat_service.handle_chat(
                db, message="hello", session_id="missing", workflow=FakeWorkflow()
            )
        except chat_service.SessionNotFoundError:
            pass
        else:
            raise AssertionError("Expected SessionNotFoundError")


def test_list_sessions_and_citations():
    workflow = FakeWorkflow()
    with SessionLocal() as db:
        response = chat_service.handle_chat(db, message="Question", workflow=workflow)
        citation_id = response["citations"][0]["id"]
    with SessionLocal() as db:
        sessions = chat_service.list_sessions(db)
        assert sessions[0]["message_count"] == 2
        citation = chat_service.get_citation(db, citation_id)
        assert citation["page_number"] == 2
        assert citation["source_type"] == "internal"


def test_chat_and_citation_endpoints(monkeypatch):
    monkeypatch.setattr(chat_service, "get_workflow", lambda: FakeWorkflow())
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert "pinecone" in health.json()

        response = client.post(
            "/api/chat", json={"message": "What is Ashwagandha?", "session_id": None}
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "completed"
        assert payload["verification"]["is_valid"] is True
        assert payload["citations"]

        session_id = payload["session_id"]
        citation_id = payload["citations"][0]["id"]

        detail = client.get(f"/api/sessions/{session_id}")
        assert detail.status_code == 200
        assert len(detail.json()["messages"]) == 2

        citation = client.get(f"/api/citations/{citation_id}")
        assert citation.status_code == 200
        assert citation.json()["quoted_text"]

        sessions = client.get("/api/sessions")
        assert sessions.status_code == 200
        assert any(item["id"] == session_id for item in sessions.json())

        missing = client.get("/api/sessions/does-not-exist")
        assert missing.status_code == 404


def test_chat_validation_and_missing_session(monkeypatch):
    monkeypatch.setattr(chat_service, "get_workflow", lambda: FakeWorkflow())
    with TestClient(app) as client:
        invalid = client.post("/api/chat", json={"message": ""})
        assert invalid.status_code == 422
        missing = client.post(
            "/api/chat", json={"message": "hello", "session_id": "missing"}
        )
        assert missing.status_code == 404
