"""Tavily Search client integration."""
from __future__ import annotations

import logging
import re
from typing import Any

from config import Settings, settings

logger = logging.getLogger(__name__)

INDIA_QUERY_PATTERN = re.compile(r"\b(?:india|indian|bharat)\b", re.IGNORECASE)


class WebSearchError(RuntimeError):
    """Tavily request failed."""


class WebSearchUnavailableError(WebSearchError):
    """Tavily is disabled or not configured."""


class WebSearchService:
    """Fetch and normalise external search evidence with Tavily's SDK."""

    def __init__(self, cfg: Settings | None = None, client: Any | None = None) -> None:
        self.cfg = cfg or settings
        self._client = client

    @property
    def available(self) -> bool:
        return bool(self.cfg.tavily_configured and self.cfg.enable_web_search)

    def search(self, query: str, max_results: int | None = None) -> list[dict[str, Any]]:
        if not query or not query.strip():
            return []
        if not self.cfg.enable_web_search:
            raise WebSearchUnavailableError("Web search is disabled by configuration")
        if not self.cfg.tavily_configured:
            raise WebSearchUnavailableError("TAVILY_API_KEY is not configured")

        scoped_query = _scope_query_to_india(query)
        try:
            client = self._client or _create_tavily_client(self.cfg.tavily_api_key)
            body = client.search(
                query=scoped_query,
                search_depth=self.cfg.tavily_search_depth,
                max_results=max_results or self.cfg.tavily_max_results,
                include_answer=False,
                include_raw_content=False,
                include_images=False,
                include_favicon=False,
                timeout=self.cfg.tavily_timeout_seconds,
            )
        except WebSearchUnavailableError:
            raise
        except Exception as exc:
            raise WebSearchError(f"Tavily search failed: {exc}") from exc
        if not isinstance(body, dict):
            raise WebSearchError(f"Unexpected Tavily response type: {type(body).__name__}")

        raw_results = body.get("results")
        if not isinstance(raw_results, list):
            logger.warning("Tavily response did not contain a results list: %s", sorted(body))
            return []

        results: list[dict[str, Any]] = []
        for item in raw_results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            url = str(item["url"])
            results.append(
                {
                    "source_type": "external",
                    "title": item.get("title") or url,
                    "url": url,
                    "content": item.get("content") or item.get("snippet") or "",
                    "published_date": item.get("published_date") or item.get("published"),
                    "score": item.get("score"),
                }
            )
        logger.info("Tavily returned %s external results", len(results))
        return results


def _scope_query_to_india(query: str) -> str:
    """Default external research to India unless the caller already scoped it."""
    normalised_query = query.strip()
    if INDIA_QUERY_PATTERN.search(normalised_query):
        return normalised_query
    return f"{normalised_query} in India"


def _create_tavily_client(api_key: str) -> Any:
    """Create the official Tavily client only when a search is requested."""
    try:
        from tavily import TavilyClient
    except ImportError as exc:
        raise WebSearchUnavailableError(
            "Tavily client is not installed. Install the 'tavily-python' package."
        ) from exc
    return TavilyClient(api_key=api_key)


def get_web_search_service(cfg: Settings | None = None) -> WebSearchService:
    return WebSearchService(cfg)
