"""AYURIP API routes. Thin transport layer only."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session as OrmSession

from api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    HealthResponse,
    SessionDetail,
    SessionSummary,
)
from services import chat_service
from storage.db import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ayurip"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: OrmSession = Depends(get_db)) -> dict:
    try:
        return chat_service.handle_chat(
            db,
            message=request.message,
            session_id=request.session_id,
            user_id=request.user_id,
        )
    except chat_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/citations/{citation_id}", response_model=CitationOut)
def get_citation(citation_id: str, db: OrmSession = Depends(get_db)) -> dict:
    try:
        return chat_service.get_citation(db, citation_id)
    except chat_service.CitationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Citation not found") from exc


@router.get("/sessions", response_model=list[SessionSummary])
def get_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: OrmSession = Depends(get_db),
) -> list[dict]:
    return chat_service.list_sessions(db, limit=limit, offset=offset)


@router.get("/sessions/{session_id}", response_model=SessionDetail)
def get_session(session_id: str, db: OrmSession = Depends(get_db)) -> dict:
    try:
        return chat_service.get_session_detail(db, session_id)
    except chat_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc


@router.get("/health", response_model=HealthResponse)
def get_health() -> dict:
    return chat_service.health()
