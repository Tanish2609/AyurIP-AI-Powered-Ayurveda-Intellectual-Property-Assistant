from __future__ import annotations

import pytest

from config import settings
from services.web_search import WebSearchError, WebSearchService, WebSearchUnavailableError


class FakeClient:
    def __init__(self, response: object):
        self.response = response
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _cfg(**overrides):
    values = {"tavily_api_key": "test-key", "tavily_max_results": 2, "enable_web_search": True}
    values.update(overrides)
    return settings.model_copy(update=values)


def test_search_normalises_external_results():
    client = FakeClient({"results": [{"title": "Example", "url": "https://example.test/a", "content": "Snippet", "published_date": "2026-02-01", "score": 0.9}]})
    results = WebSearchService(_cfg(), client=client).search("query")
    assert results[0]["url"] == "https://example.test/a"
    assert results[0]["source_type"] == "external"
    assert client.calls[0]["query"] == "query in India"
    assert client.calls[0]["include_answer"] is False


@pytest.mark.parametrize("query", ["Ayurveda in India", "Indian patent law", "Bharat IP policy"])
def test_search_preserves_existing_india_scope(query):
    client = FakeClient({"results": []})

    WebSearchService(_cfg(), client=client).search(query)

    assert client.calls[0]["query"] == query


def test_unauthorized_response_is_clear():
    client = FakeClient(RuntimeError("Unauthorized: missing or invalid API key."))
    with pytest.raises(WebSearchError, match="Tavily search failed.*invalid API key"):
        WebSearchService(_cfg(), client=client).search("query")


def test_missing_key_is_clear_error():
    with pytest.raises(WebSearchUnavailableError, match="TAVILY_API_KEY"):
        WebSearchService(_cfg(tavily_api_key=""), client=FakeClient({})).search("query")


def test_disabled_web_search_is_rejected():
    with pytest.raises(WebSearchUnavailableError, match="disabled"):
        WebSearchService(_cfg(enable_web_search=False), client=FakeClient({})).search("query")


def test_unexpected_response_is_clear_error():
    client = FakeClient([])
    with pytest.raises(WebSearchError, match="Unexpected Tavily response type"):
        WebSearchService(_cfg(), client=client).search("query")
