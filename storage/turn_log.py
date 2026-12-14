"""Per-turn observability log."""
from __future__ import annotations

import logging
from typing import Any

from storage.db import session_scope
from storage.models import TurnLog

logger = logging.getLogger(__name__)


def record_turn(
    *,
    session_id: str | None,
    user_query: str,
    scope_decision: str | None = None,
    scope_reason: str | None = None,
    retrieved_chunk_ids: list[str] | None = None,
    external_search_used: bool = False,
    agents_status: list[dict[str, Any]] | None = None,
    verification_result: dict[str, Any] | None = None,
    final_status: str = "unknown",
    retry_count: int = 0,
    error: str | None = None,
    duration_ms: float = 0.0,
) -> str | None:
    """Persist one turn. Failure to log must not take down the user request,
    but is always reported to the logger with context."""
    try:
        with session_scope() as db:
            row = TurnLog(
                session_id=session_id,
                user_query=user_query,
                scope_decision=scope_decision,
                scope_reason=scope_reason,
                retrieved_chunk_ids=retrieved_chunk_ids,
                external_search_used=external_search_used,
                agents_status=agents_status,
                verification_result=verification_result,
                final_status=final_status,
                retry_count=retry_count,
                error=error,
                duration_ms=duration_ms,
            )
            db.add(row)
            db.flush()
            return row.id
    except Exception:
        logger.exception(
            "Failed to write turn log (session_id=%s, status=%s)", session_id, final_status
        )
        return None
