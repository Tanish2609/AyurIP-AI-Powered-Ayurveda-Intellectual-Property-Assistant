"""Chat, session, citation and health business logic.

Routes stay thin; this module owns persistence and workflow invocation.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session as OrmSession

from config import settings
from orchestrator.graph import AyuripWorkflow, get_workflow
from services.citation_service import citations_to_response
from services.client import describe_llm_config
from services.pinecone_client import pinecone_health
from storage.db import check_db
from storage.models import Answer, Citation, Message, Session, utcnow
from storage.turn_log import record_turn

logger = logging.getLogger(__name__)


class SessionNotFoundError(LookupError):
    pass


class CitationNotFoundError(LookupError):
    pass


def create_session(db: OrmSession, *, user_id: str | None = None, title: str = "New conversation") -> Session:
    session = Session(user_id=user_id, title=title[:200] or "New conversation")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def list_sessions(db: OrmSession, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    stmt = (
        select(Session, func.count(Message.id))
        .outerjoin(Message, Message.session_id == Session.id)
        .group_by(Session.id)
        .order_by(Session.updated_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.execute(stmt).all()
    return [
        {
            "id": session.id,
            "user_id": session.user_id,
            "title": session.title,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "message_count": count,
        }
        for session, count in rows
    ]


def _answer_dict(answer: Answer | None) -> dict[str, Any] | None:
    if answer is None:
        return None
    return {
        "id": answer.id,
        "status": answer.status,
        "verification_status": answer.verification_status,
        "created_at": answer.created_at,
        "citations": citations_to_response(answer.citations),
    }


def get_session_detail(db: OrmSession, session_id: str) -> dict[str, Any]:
    session = db.get(Session, session_id)
    if session is None:
        raise SessionNotFoundError(session_id)
    messages = [
        {
            "id": message.id,
            "role": message.role,
            "content": message.content,
            "created_at": message.created_at,
            "answer": _answer_dict(message.answer),
        }
        for message in session.messages
    ]
    return {
        "id": session.id,
        "user_id": session.user_id,
        "title": session.title,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "messages": messages,
    }


def get_citation(db: OrmSession, citation_id: str) -> dict[str, Any]:
    citation = db.get(Citation, citation_id)
    if citation is None:
        raise CitationNotFoundError(citation_id)
    return citations_to_response([citation])[0]


def _verification_status(verification: dict[str, Any] | None, requires_escalation: bool) -> str:
    if verification is None:
        return "escalated" if requires_escalation else "not_run"
    return "valid" if verification.get("is_valid") else "invalid"


def _persist_turn(
    db: OrmSession,
    *,
    session: Session,
    result: dict[str, Any],
) -> tuple[Message, Answer, list[Citation]]:
    answer_text = str(result.get("final_answer") or "").strip()
    if not answer_text:
        answer_text = "AYURIP could not produce an answer for this request."
    status = str(result.get("status") or "completed")
    verification = result.get("verification_result")
    requires_escalation = bool(result.get("requires_escalation"))

    assistant = Message(session_id=session.id, role="assistant", content=answer_text)
    db.add(assistant)
    db.flush()

    answer = Answer(
        message_id=assistant.id,
        answer_text=answer_text,
        status=status,
        verification_status=_verification_status(verification, requires_escalation),
    )
    db.add(answer)
    db.flush()

    for citation in result.get("citations") or []:
        metadata = dict(citation.get("metadata") or {})
        if citation.get("label"):
            metadata["label"] = citation["label"]
        db.add(
            Citation(
                answer_id=answer.id,
                source_type=str(citation.get("source_type") or "internal"),
                source_id=citation.get("source_id"),
                source_name=str(citation.get("source_name") or "Unknown source"),
                page_number=citation.get("page_number"),
                url=citation.get("url"),
                quoted_text=citation.get("quoted_text"),
                citation_metadata=metadata or None,
            )
        )
    session.updated_at = utcnow()
    db.commit()
    db.refresh(assistant)
    db.refresh(answer)
    saved_citations = (
        db.execute(
            select(Citation)
            .where(Citation.answer_id == answer.id)
            .order_by(Citation.created_at)
        )
        .scalars()
        .all()
    )
    return assistant, answer, list(saved_citations)


def handle_chat(
    db: OrmSession,
    *,
    message: str,
    session_id: str | None = None,
    user_id: str | None = None,
    workflow: AyuripWorkflow | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    message = message.strip()
    if not message:
        raise ValueError("Message cannot be empty")

    if session_id:
        session = db.get(Session, session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        history = [
            {"role": item.role, "content": item.content}
            for item in session.messages
            if item.role in {"user", "assistant"}
        ]
        if user_id and not session.user_id:
            session.user_id = user_id
    else:
        session = Session(
            user_id=user_id,
            title=message[:80] + ("..." if len(message) > 80 else ""),
        )
        db.add(session)
        db.flush()
        history = []

    user_message = Message(session_id=session.id, role="user", content=message)
    db.add(user_message)
    # Release the write lock before the slow agent workflow runs. Holding a
    # SQLite write transaction across LLM/Pinecone calls blocks other chats.
    db.commit()

    result: dict[str, Any]
    error: str | None = None
    try:
        workflow = workflow or get_workflow()
        result = workflow.invoke(
            user_query=message,
            session_id=session.id,
            user_id=session.user_id,
            messages=history,
        )
        error = result.get("error")
    except Exception as exc:
        logger.exception("Chat workflow failed")
        error = f"Workflow failed: {exc}"
        result = {
            "final_answer": (
                "AYURIP could not complete this request because an internal error "
                "occurred. Please try again or consult the server logs."
            ),
            "status": "error",
            "requires_escalation": True,
            "verification_result": None,
            "citations": [],
            "trace": [],
        }

    try:
        assistant, answer, saved_citations = _persist_turn(
            db,
            session=session,
            result=result,
        )
    except Exception:
        db.rollback()
        logger.exception("Failed to persist chat turn")
        raise

    duration_ms = (time.perf_counter() - started) * 1000
    scope = result.get("scope_result") or {}
    record_turn(
        session_id=session.id,
        user_query=message,
        scope_decision=(
            "in_scope" if scope.get("is_in_scope") else "out_of_scope"
            if scope
            else None
        ),
        scope_reason=scope.get("reason"),
        retrieved_chunk_ids=[
            str(doc.get("chunk_id"))
            for doc in result.get("retrieved_documents") or []
            if doc.get("chunk_id")
        ],
        external_search_used=bool(result.get("web_results")),
        agents_status=result.get("trace") or [],
        verification_result=result.get("verification_result"),
        final_status=str(result.get("status") or "unknown"),
        retry_count=int(result.get("retry_count") or 0),
        error=error,
        duration_ms=duration_ms,
    )

    response_citations = citations_to_response(saved_citations)
    verification = result.get("verification_result")
    return {
        "session_id": session.id,
        "answer": answer.answer_text,
        "status": answer.status,
        "citations": response_citations,
        "verification": verification,
        "requires_escalation": bool(result.get("requires_escalation")),
        "retry_count": int(result.get("retry_count") or 0),
        "trace": result.get("trace") or [],
    }


def health() -> dict[str, Any]:
    db_ok, _db_error = check_db()
    pinecone = pinecone_health()
    llm = describe_llm_config()
    retrieval = {
        "bm25_corpus_present": settings.chunks_path.exists(),
        "index_manifest_present": settings.manifest_path.exists(),
        "chunk_corpus": str(settings.chunks_path),
        "embedding_model": settings.pinecone_embed_model,
        "rerank_enabled": settings.rerank_enabled,
    }
    try:
        retrieval["embedding_dimension"] = settings.embedding_dimension
    except ValueError as exc:
        retrieval["embedding_dimension"] = None
        retrieval["configuration_error"] = str(exc)
    tavily = {
        "configured": settings.tavily_configured,
        "enabled": settings.enable_web_search,
    }
    healthy = (
        db_ok
        and llm.get("configured", False)
        and pinecone.get("index_exists", False)
        and pinecone.get("contract_ok", False)
        and retrieval["bm25_corpus_present"]
    )
    return {
        "status": "ok" if healthy else "degraded",
        "api": "ok",
        "database": {
            "connected": db_ok,
            "detail": None if db_ok else "database check failed; see server logs",
        },
        "pinecone": pinecone,
        "llm": llm,
        "tavily": tavily,
        "retrieval": retrieval,
    }
