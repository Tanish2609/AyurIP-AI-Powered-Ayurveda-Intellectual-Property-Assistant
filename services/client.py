"""Centralised LLM access.

Every agent goes through this module; provider details live only here and in
the environment. Nothing in the application hardcodes a provider or model.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Base error for LLM configuration or invocation problems."""


class LLMConfigurationError(LLMError):
    """Raised when the LLM is not configured."""


class LLMInvocationError(LLMError):
    """Raised when the provider call or structured parsing fails."""


def llm_configured() -> bool:
    return settings.llm_configured


@lru_cache(maxsize=8)
def _build_llm(model: str) -> BaseChatModel:
    if not settings.llm_configured:
        raise LLMConfigurationError(
            "LLM_API_KEY is not configured. Set it in the environment or .env file."
        )
    try:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url or None,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    except Exception as exc:
        logger.exception("Failed to initialise the chat model")
        raise LLMConfigurationError(f"Could not initialise the chat model: {exc}") from exc


def get_llm(model: str | None = None) -> BaseChatModel:
    """Return a configured chat model cached per model name."""
    return _build_llm(model or settings.llm_model)


def invoke_text(messages: list[BaseMessage], *, model: str | None = None) -> str:
    try:
        response = get_llm(model=model).invoke(messages)
    except LLMError:
        raise
    except Exception as exc:
        logger.exception("LLM invocation failed")
        raise LLMInvocationError(f"LLM invocation failed: {exc}") from exc
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def invoke_structured(
    schema: type[T],
    messages: list[BaseMessage],
    *,
    model: str | None = None,
) -> T:
    """Call the model with a Pydantic schema. Tries two structured-output
    strategies because OpenAI-compatible providers differ in support."""
    llm = get_llm(model=model)
    last_error: Exception | None = None
    for method in ("json_schema", "function_calling"):
        try:
            structured = llm.with_structured_output(schema, method=method)  # type: ignore[arg-type]
            result = structured.invoke(messages)
            if result is None:
                raise LLMInvocationError("Structured output was empty")
            if not isinstance(result, schema):
                result = schema.model_validate(result)
            return result
        except Exception as exc:  # try the next strategy
            last_error = exc
            logger.warning("Structured output method %s failed: %s", method, exc)
    logger.error("All structured-output strategies failed", exc_info=last_error)
    raise LLMInvocationError(
        f"Structured LLM call failed: {last_error}"
    ) from last_error


def describe_llm_config() -> dict[str, Any]:
    """Non-sensitive configuration summary for /health."""
    return {
        "configured": settings.llm_configured,
        "model": settings.llm_model if settings.llm_configured else None,
        "base_url_host": _host_only(settings.llm_base_url) if settings.llm_configured else None,
    }


def _host_only(url: str) -> str | None:
    if not url:
        return None
    from urllib.parse import urlparse

    return urlparse(url).hostname
