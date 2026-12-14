from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from ingestion.chunker import chunk_document
from ingestion.build_index import build_index, plan_incremental, removed_source_chunk_ids
from ingestion.loader import load_file, load_directory
from ingestion.metadata import validate_chunk_record
from config import settings


def _make_pdf(path: Path, pages: list[str]) -> Path:
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    document.save(path)
    document.close()
    return path


def _assert_valid(record: dict) -> None:
    metadata = record["metadata"]
    assert metadata["source_id"]
    assert metadata["source_name"]
    assert metadata["page_number"] >= 1
    assert metadata["chunk_id"] == record["chunk_id"]
    assert metadata["is_verified"] is False
    assert metadata["topic"] is None
    assert metadata["jurisdiction"] is None
    assert metadata["content_hash"]


def test_pdf_load_preserves_pages(tmp_path: Path):
    pdf = _make_pdf(
        tmp_path / "ayurveda.pdf",
        ["Ashwagandha is described in classical Ayurvedic texts.", "Second page content."],
    )
    document = load_file(pdf)
    assert document.source_name == "ayurveda.pdf"
    assert len(document.pages) == 2
    assert [page.page_number for page in document.pages] == [1, 2]
    assert "Ashwagandha" in document.pages[0].text
    assert document.errors == []


def test_blank_pdf_page_is_reported_not_dropped(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "blank.pdf", ["", "Text on page two"])
    document = load_file(pdf)
    assert len(document.pages) == 2
    assert document.pages[0].page_number == 1
    assert any("page 1" in error for error in document.errors)


def test_text_and_markdown_loading(tmp_path: Path):
    txt = tmp_path / "note.txt"
    txt.write_text("A plain text note.", encoding="utf-8")
    md = tmp_path / "note.md"
    md.write_text("# Heading\n\nMarkdown body.", encoding="utf-8")
    txt_doc = load_file(txt)
    md_doc = load_file(md)
    assert txt_doc.pages[0].page_number == 1
    assert md_doc.title == "Heading"


def test_chunk_ids_are_stable_and_page_metadata_is_preserved(tmp_path: Path):
    pdf = _make_pdf(
        tmp_path / "doc.pdf",
        ["Ashwagandha is a medicinal plant used in Ayurveda. It has documented uses."],
    )
    document = load_file(pdf)
    first = chunk_document(document, chunk_size=300, chunk_overlap=40)
    second = chunk_document(document, chunk_size=300, chunk_overlap=40)
    assert [c["chunk_id"] for c in first] == [c["chunk_id"] for c in second]
    assert all(c["metadata"]["page_number"] == 1 for c in first)
    for record in first:
        _assert_valid(record)
        validate_chunk_record(record)


def test_curated_fact_ids_use_atomic_fact_chunks(tmp_path: Path):
    pdf = _make_pdf(
        tmp_path / "ayurip-kb.pdf",
        [
            "PAT-03 Patent law fact with a source [S2]. VERIFY\n"
            "NDPS-01 Cannabis regulation fact [S10]."
        ],
    )
    chunks = chunk_document(load_file(pdf), chunk_size=300, chunk_overlap=40)
    assert [chunk["metadata"]["fact_id"] for chunk in chunks] == ["PAT-03", "NDPS-01"]
    assert chunks[0]["metadata"]["topic"] == "patent_law"
    assert chunks[0]["metadata"]["document_id"] == "AYURIP-KB-001"
    assert chunks[0]["metadata"]["document_version"] == "2.0"
    assert chunks[0]["metadata"]["source_ids"] == ["S2"]
    assert chunks[0]["metadata"]["verify_flag"] is True
    assert chunks[0]["metadata"]["page_number"] == 1
    assert "VERIFY" not in chunks[0]["text"]


def test_long_text_is_split_without_losing_metadata(tmp_path: Path):
    text = " ".join(
        f"Sentence {i} describes a documented Ayurvedic concept." for i in range(120)
    )
    md = tmp_path / "long.md"
    md.write_text(text, encoding="utf-8")
    document = load_file(md)
    chunks = chunk_document(document, chunk_size=400, chunk_overlap=80)
    assert len(chunks) > 1
    assert all(c["metadata"]["page_number"] == 1 for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert max(len(c["text"]) for c in chunks) < 900


def test_unsupported_file_is_rejected(tmp_path: Path):
    path = tmp_path / "file.docx"
    path.write_text("unsupported", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(path)


def test_load_directory_continues_after_bad_file(tmp_path: Path):
    (tmp_path / "good.md").write_text("# Good\n\nContent.", encoding="utf-8")
    (tmp_path / "bad.pdf").write_bytes(b"not a real pdf")
    documents, errors = load_directory(tmp_path)
    assert [doc.source_name for doc in documents] == ["good.md"]
    assert errors


def test_same_filename_in_different_directories_keeps_distinct_identities(tmp_path: Path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "intro.md").write_text(
            f"# {sub}\n\nUnique content for {sub} only.", encoding="utf-8"
        )
    documents, errors = load_directory(tmp_path)
    assert not errors
    assert len(documents) == 2
    assert len({doc.source_id for doc in documents}) == 2
    records = [chunk for doc in documents for chunk in chunk_document(doc)]
    assert len({record["chunk_id"] for record in records}) == len(records)


def test_load_directory_reports_extraction_warnings(tmp_path: Path):
    _make_pdf(tmp_path / "blank.pdf", ["", "Text on page two"])
    documents, errors = load_directory(tmp_path)
    assert len(documents) == 1
    assert any("page 1" in error for error in errors)


def test_metadata_validation_rejects_missing_source(tmp_path: Path):
    md = tmp_path / "doc.md"
    md.write_text("Some documented content in a sentence.", encoding="utf-8")
    chunk = chunk_document(load_file(md), chunk_size=500)[0]
    broken = {**chunk, "metadata": {**chunk["metadata"], "source_id": ""}}
    with pytest.raises(ValueError):
        validate_chunk_record(broken)


def test_category_only_populated_when_supplied(tmp_path: Path):
    md = tmp_path / "doc.md"
    md.write_text("Documented content about a traditional practice.", encoding="utf-8")
    doc = load_file(md)
    no_category = chunk_document(doc, chunk_size=500)[0]
    assert no_category["metadata"]["category"] is None
    with_category = chunk_document(doc, chunk_size=500, category="reference")[0]
    assert with_category["metadata"]["category"] == "reference"


def test_build_index_dry_run_writes_shared_corpus(tmp_path: Path):
    from retrieval.bm25 import BM25Retriever

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ayurveda.md").write_text(
        "# Reference\n\nAshwagandha is documented in this curated reference text. "
        "It is used here only as a test fixture, not as a knowledge claim.",
        encoding="utf-8",
    )
    if settings.manifest_path.exists():
        settings.manifest_path.unlink()
    summary = build_index(input_dir=raw, dry_run=True)
    assert summary["documents"] == 1
    assert summary["chunks"] >= 1
    assert settings.chunks_path.exists()
    assert not settings.manifest_path.exists()

    results = BM25Retriever(corpus_path=settings.chunks_path).search("ashwagandha")
    assert results
    assert results[0]["metadata"]["source_name"] == "ayurveda.md"


def _rec(chunk_id: str, content_hash: str) -> dict:
    return {"chunk_id": chunk_id, "metadata": {"content_hash": content_hash}}


def test_incremental_plan_skips_unchanged_and_deletes_superseded():
    existing = {
        "s1": {"a": "h1"},          # unchanged
        "s2": {"b": "h2"},          # changed: b replaced by c
        "old": {"z": "hz"},         # source no longer present
    }
    grouped = {
        "s1": [_rec("a", "h1")],
        "s2": [_rec("c", "h3")],
    }
    to_delete, to_upsert, skipped = plan_incremental(existing, grouped, full=False)
    assert skipped == ["s1"]
    assert to_delete == ["b"]
    assert [record["chunk_id"] for record in to_upsert] == ["c"]

    removed, removed_ids = removed_source_chunk_ids(existing, grouped)
    assert removed == ["old"]
    assert removed_ids == ["z"]


def test_incremental_full_reuploads_every_source():
    existing = {"s1": {"a": "h1"}}
    grouped = {"s1": [_rec("a", "h1")]}
    to_delete, to_upsert, skipped = plan_incremental(existing, grouped, full=True)
    assert skipped == []
    assert to_delete == []
    assert len(to_upsert) == 1
