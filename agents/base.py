"""Common base class for all AYURIP agents."""
from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from config import Settings, settings
from services.client import invoke_structured, invoke_text
from services.prompt_service import render_prompt


class AgentExecutionError(RuntimeError):
    """Raised when an agent cannot produce a usable result."""


@dataclass
class EvidenceBundle:
    """Evidence presented to the answer and verifier agents.

    Labels are stable within a single turn: KB1, KB2, ... and WEB1, WEB2, ...
    They let the model cite evidence without ever inventing source metadata.
    """

    text: str
    kb_sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    web_sources: dict[str, dict[str, Any]] = field(default_factory=dict)

    def labels(self) -> list[str]:
        return [*self.kb_sources.keys(), *self.web_sources.keys()]

    def get(self, label: str) -> dict[str, Any] | None:
        return self.kb_sources.get(label) or self.web_sources.get(label)


def _doc_field(doc: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in doc and doc[key] is not None:
        return doc[key]
    metadata = doc.get("metadata") or {}
    return metadata.get(key, default)


def format_history(messages: list[Any] | None, limit: int = 6) -> str:
    """Render recent turns for prompts without leaking internal state."""
    if not messages:
        return "(no previous turns)"
    rendered: list[str] = []
    for message in messages[-limit:]:
        if isinstance(message, dict):
            role = str(message.get("role", "unknown"))
            content = str(message.get("content", ""))
        else:
            role = str(getattr(message, "type", getattr(message, "role", "unknown")))
            role = {"human": "user", "ai": "assistant", "system": "system"}.get(role, role)
            content = str(getattr(message, "content", ""))
        content = content.strip()
        if not content:
            continue
        if len(content) > 1500:
            content = content[:1500] + "..."
        rendered.append(f"{role.upper()}: {content}")
    return "\n\n".join(rendered) or "(no previous turns)"


def build_evidence_bundle(
    documents: list[dict[str, Any]] | None,
    web_results: list[dict[str, Any]] | None,
) -> EvidenceBundle:
    lines: list[str] = []
    kb_sources: dict[str, dict[str, Any]] = {}
    web_sources: dict[str, dict[str, Any]] = {}

    for index, doc in enumerate(documents or [], start=1):
        label = f"KB{index}"
        kb_sources[label] = doc
        source_name = _doc_field(doc, "source_name", "AYURIP knowledge base")
        page = _doc_field(doc, "page_number", "n/a")
        chunk_id = _doc_field(doc, "chunk_id", "unknown")
        score = doc.get("rerank_score")
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
        lines.append(
            f"[{label}] source={source_name} | page={page} | chunk_id={chunk_id} "
            f"| relevance={score_text}\n{doc.get('text', '').strip()}"
        )

    for index, result in enumerate(web_results or [], start=1):
        label = f"WEB{index}"
        web_sources[label] = result
        published = result.get("published_date") or "unknown"
        lines.append(
            f"[{label}] EXTERNAL WEB RESULT | title={result.get('title', 'Untitled')} "
            f"| url={result.get('url', '')} | published={published}\n"
            f"{str(result.get('content', '')).strip()}"
        )

    if not lines:
        text = "(No evidence was retrieved.)"
    else:
        text = "\n\n".join(lines)
    return EvidenceBundle(text=text, kb_sources=kb_sources, web_sources=web_sources)


class BaseAgent(abc.ABC):
    """Reusable agent scaffolding: prompt loading, LLM access, logging, tracing.

    Subclasses return only the state keys they own.
    """

    name: str = "base_agent"

    def __init__(
        self,
        *,
        llm: BaseChatModel | None = None,
        app_settings: Settings | None = None,
    ) -> None:
        self.llm = llm
        self.settings = app_settings or settings
        self.logger = logging.getLogger(f"ayurip.agents.{self.name}")

    @abc.abstractmethod
    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute the agent and return a partial state update."""

    # ------------------------------------------------------------- prompts
    def prompt(self, name: str | None = None, **values: object) -> str:
        return render_prompt(name or self.name, **values)

    # -------------------------------------------------------------- models
    @property
    def _model(self) -> BaseChatModel:
        if self.llm is None:
            from services.client import get_llm

            return get_llm()
        return self.llm

    def call_structured(
        self,
        schema: type[BaseModel],
        system_prompt: str,
        user_content: str,
    ) -> BaseModel:
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
        try:
            if self.llm is not None:
                structured = self.llm.with_structured_output(schema)
                result = structured.invoke(messages)
                if result is None:
                    raise AgentExecutionError("The model returned an empty structured result")
                if not isinstance(result, schema):
                    result = schema.model_validate(result)
                return result
            return invoke_structured(schema, messages)
        except AgentExecutionError:
            raise
        except Exception as exc:
            self.logger.exception("%s structured call failed", self.name)
            raise AgentExecutionError(f"{self.name} failed: {exc}") from exc

    def call_text(self, system_prompt: str, user_content: str) -> str:
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
        try:
            if self.llm is not None:
                response = self.llm.invoke(messages)
                content = getattr(response, "content", response)
                return str(content)
            return invoke_text(messages)
        except Exception as exc:
            self.logger.exception("%s text call failed", self.name)
            raise AgentExecutionError(f"{self.name} failed: {exc}") from exc

    # -------------------------------------------------------------- tracing
    def trace(
        self,
        status: str = "completed",
        detail: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "agent": self.name,
            "status": status,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        if detail:
            entry["detail"] = detail
        if extra:
            entry.update(extra)
        return entry
