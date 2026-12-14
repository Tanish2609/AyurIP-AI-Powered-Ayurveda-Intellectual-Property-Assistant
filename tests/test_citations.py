from __future__ import annotations

from services.citation_service import build_citations, referenced_labels


KB_DOC = {
    "chunk_id": "c1",
    "text": "Ashwagandha is described in the ingested reference document.",
    "source_id": "s1",
    "source_name": "reference.md",
    "page_number": 4,
    "metadata": {"chunk_id": "c1", "source_id": "s1", "source_name": "reference.md"},
}

WEB_DOC = {
    "title": "External page",
    "url": "https://example.test/page",
    "content": "External content used for context.",
    "published_date": "2026-03-01",
}


def test_citations_are_built_only_from_retrieved_labels():
    kb_sources = {"KB1": KB_DOC}
    web_sources = {"WEB1": WEB_DOC}
    citations = build_citations(
        answer="Internal claim [KB1]. External context [WEB1]. Fake [KB9].",
        used_source_labels=["KB9"],
        kb_sources=kb_sources,
        web_sources=web_sources,
    )
    assert [c["label"] for c in citations] == ["KB1", "WEB1"]
    assert citations[0]["source_type"] == "internal"
    assert citations[0]["page_number"] == 4
    assert citations[0]["metadata"]["chunk_id"] == "c1"
    assert citations[1]["source_type"] == "external"
    assert citations[1]["url"] == WEB_DOC["url"]
    assert citations[1]["metadata"]["published_date"] == "2026-03-01"


def test_unknown_labels_are_not_fabricated():
    citations = build_citations(
        answer="Claim [KB9].",
        used_source_labels=["KB9"],
        kb_sources={},
        web_sources={},
    )
    assert citations == []


def test_missing_page_stays_none():
    doc = {**KB_DOC, "page_number": None}
    citations = build_citations(
        answer="Claim [KB1].",
        used_source_labels=["KB1"],
        kb_sources={"KB1": doc},
        web_sources={},
    )
    assert citations[0]["page_number"] is None


def test_referenced_labels_are_deduplicated_in_order():
    labels = referenced_labels("A [KB2] B [KB1] C [KB2].", ["WEB1"])
    assert labels == ["KB2", "KB1", "WEB1"]
