"""Semantic-aware chunking that preserves page references and definitions.

Chunks are packed from complete sentences/paragraph units up to a configurable
character budget. Overlap is taken on whole units, never mid-sentence. Pages are
never merged, so page numbers remain exact.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from ingestion.loader import LoadedDocument
from ingestion.metadata import (
    build_metadata,
    stable_chunk_id,
    validate_chunk_record,
)

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_HEADING = re.compile(r"^#{1,6}\s+")
_WHITESPACE = re.compile(r"[ \t]+")

# Curated AYURIP knowledge-base PDFs use stable fact IDs (for example PAT-03,
# BIO-05 and NDPS-01). Preserve those authored boundaries instead of applying
# arbitrary overlapping chunks to them.
_FACT_RE = re.compile(r"(?m)^[ \t]*([A-Z][A-Z0-9]{1,9}-\d{2})[ \t]*(.*)$")
_SOURCE_RE = re.compile(r"\[([^\]]+)\]")
_VERIFY_RE = re.compile(r"\bVERIFY\b", re.IGNORECASE)
_KB_TOPIC_BY_PREFIX = {
    "KEY": "headline_facts", "PAT": "patent_law", "NOV": "novartis_case",
    "AYG": "ayush_patent_guidelines", "PR": "patent_rules",
    "BIO": "biodiversity_abs", "ABS": "biodiversity_abs",
    "NAG": "nagoya_protocol", "GRA": "wipo_gratk",
    "TKDL": "traditional_knowledge_digital_library", "CASE": "biopiracy_cases",
    "GI": "geographical_indications", "DCA": "ayush_drug_regulation",
    "INST": "institutions_policy", "NDPS": "ndps_act", "CAN": "cannabis_hemp",
    "REG": "ayush_drug_regulation", "ADV": "drug_advertising",
    "RX": "prescription_drugs", "PLT": "medicinal_plants",
    "PUB": "public_tkdl_alternatives", "DATA": "ayush_patent_landscape",
    "D": "conflicts_uncertainties",
}
_KB_JURISDICTION_BY_TOPIC = {
    "headline_facts": "IN", "patent_law": "IN", "novartis_case": "IN",
    "ayush_patent_guidelines": "IN", "patent_rules": "IN",
    "biodiversity_abs": "IN", "nagoya_protocol": "IN",
    "wipo_gratk": "International", "traditional_knowledge_digital_library": "IN",
    "biopiracy_cases": "US/Europe/India", "geographical_indications": "IN",
    "ayush_drug_regulation": "IN", "institutions_policy": "IN",
    "ndps_act": "IN-Central", "cannabis_hemp": "IN-State-specific",
    "drug_advertising": "IN", "prescription_drugs": "IN", "medicinal_plants": "IN",
    "public_tkdl_alternatives": "IN", "ayush_patent_landscape": "IN",
    "conflicts_uncertainties": "India/International",
}


def _clean_fact(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = _VERIFY_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip(" ;")


def _fact_source_ids(text: str) -> list[str]:
    source_ids: list[str] = []
    for bracket in _SOURCE_RE.findall(text):
        source_ids.extend(re.findall(r"\bS\d+\b", bracket))
    return sorted(set(source_ids), key=lambda source_id: int(source_id[1:]))


def _fact_topic(fact_id: str) -> str:
    return _KB_TOPIC_BY_PREFIX.get(fact_id.split("-", 1)[0], "general")


def _fact_chunks_for_page(document: LoadedDocument, page: Any, category: str | None) -> list[dict[str, Any]]:
    """Return authored fact chunks from one page, if the fact-ID format exists."""
    matches = list(_FACT_RE.finditer(page.text))
    records: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        fact_id = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(page.text)
        raw = page.text[match.start():end]
        lines = raw.splitlines()
        body_lines = [match.group(2).strip()] if match.group(2).strip() else []
        for line in lines[1:]:
            if re.search(r"Compiled\s+\d{1,2}\s+\w+\s+\d{4}", line):
                break
            if re.match(r"^\s*Page\s+\d+\s*$", line):
                continue
            body_lines.append(line)
        text = _clean_fact(" ".join(body_lines))
        if not text:
            continue
        # Fact IDs are stable within the curated document, but namespace them
        # by source so similarly named entries in another source cannot collide.
        chunk_id = f"{document.source_id}-{fact_id.lower()}"
        topic = _fact_topic(fact_id)
        metadata = build_metadata(
            source_id=document.source_id,
            source_name=document.source_name,
            page_number=page.page_number,
            chunk_id=chunk_id,
            text=text,
            title=document.title,
            category=category,
            topic=topic,
            jurisdiction=_KB_JURISDICTION_BY_TOPIC.get(topic, "IN"),
            document_id="AYURIP-KB-001",
            document_version="2.0",
            fact_id=fact_id,
            source_ids=_fact_source_ids(text),
            verify_flag=bool(_VERIFY_RE.search(raw)),
        )
        records.append(validate_chunk_record({"chunk_id": chunk_id, "text": text, "metadata": metadata}).to_record())
    return records


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        line = _WHITESPACE.sub(" ", line).strip()
        lines.append(line)
    return "\n".join(lines).strip()


def _split_units(text: str) -> list[str]:
    """Return paragraph/sentence units in reading order."""
    units: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) == 1:
        # PDF text often has single newlines only. Treat headings and bullets as
        # boundaries, then split prose into sentences.
        raw_lines = [line.strip() for line in text.split("\n") if line.strip()]
        paragraphs = []
        buffer: list[str] = []
        for line in raw_lines:
            is_boundary = bool(_HEADING.match(line)) or line.startswith(("- ", "* ", "• "))
            if is_boundary and buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
            if is_boundary:
                paragraphs.append(line)
            else:
                buffer.append(line)
        if buffer:
            paragraphs.append(" ".join(buffer))

    for paragraph in paragraphs:
        if len(paragraph) <= 500:
            units.append(paragraph)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]
        units.extend(sentences or [paragraph])
    return units


def _hard_split(unit: str, size: int, overlap: int) -> list[str]:
    """Last-resort split for a single unit longer than the budget."""
    words = unit.split()
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        addition = len(word) + (1 if current else 0)
        if current and current_len + addition > size:
            pieces.append(" ".join(current))
            carry: list[str] = []
            carry_len = 0
            for prior in reversed(current):
                if carry_len + len(prior) + 1 > overlap:
                    break
                carry.insert(0, prior)
                carry_len += len(prior) + 1
            current = carry
            current_len = carry_len
        current.append(word)
        current_len += addition
    if current:
        pieces.append(" ".join(current))
    return pieces or [unit]


def _tail_overlap(units: list[str], overlap: int) -> list[str]:
    if overlap <= 0:
        return []
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        addition = len(unit) + (1 if tail else 0)
        if total + addition > overlap:
            break
        tail.insert(0, unit)
        total += addition
    # Never carry the entire chunk forward.
    if len(tail) == len(units):
        tail = tail[1:]
    return tail


def _pack_units(units: list[str], chunk_size: int, overlap: int, min_chars: int = 80) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        text = "\n\n".join(current).strip()
        if text:
            chunks.append(text)
        carry = _tail_overlap(current, overlap)
        current = carry
        current_len = sum(len(u) + 2 for u in current)

    expanded: list[str] = []
    for unit in units:
        if len(unit) > chunk_size:
            expanded.extend(_hard_split(unit, chunk_size, overlap))
        else:
            expanded.append(unit)

    for unit in expanded:
        addition = len(unit) + (2 if current else 0)
        if current and current_len + addition > chunk_size:
            flush()
            addition = len(unit) + (2 if current else 0)
        current.append(unit)
        current_len += addition
    if current:
        text = "\n\n".join(current).strip()
        if text:
            chunks.append(text)

    # Avoid tiny trailing fragments by merging them backwards where reasonable.
    if len(chunks) >= 2 and len(chunks[-1]) < min_chars:
        merged = f"{chunks[-2]}\n\n{chunks[-1]}"
        if len(merged) <= int(chunk_size * 1.25):
            chunks[-2:] = [merged]
    return chunks


def chunk_document(
    document: LoadedDocument,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    min_chunk_chars: int = 80,
    category: str | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    seen_fact_ids: set[str] = set()

    for page in document.pages:
        fact_records = _fact_chunks_for_page(document, page, category)
        if fact_records:
            for record in fact_records:
                fact_id = str(record["metadata"]["fact_id"])
                if fact_id not in seen_fact_ids:
                    seen_fact_ids.add(fact_id)
                    records.append(record)
            continue
        text = _normalise(page.text)
        if not text:
            continue
        units = _split_units(text)
        pieces = _pack_units(units, chunk_size, chunk_overlap, min_chunk_chars)
        for piece in pieces:
            piece = piece.strip()
            if len(piece) < min_chunk_chars:
                # A short standalone page can still contain a useful definition;
                # keep it. Only warn, do not silently discard content.
                logger.info(
                    "Short chunk kept (%s chars) in %s page %s",
                    len(piece),
                    document.source_name,
                    page.page_number,
                )
            base_id = stable_chunk_id(document.source_id, page.page_number, piece)
            count = seen_ids.get(base_id, 0) + 1
            seen_ids[base_id] = count
            chunk_id = base_id if count == 1 else f"{base_id}-{count}"
            metadata = build_metadata(
                source_id=document.source_id,
                source_name=document.source_name,
                page_number=page.page_number,
                chunk_id=chunk_id,
                text=piece,
                title=document.title,
                category=category,
            )
            record = {"chunk_id": chunk_id, "text": piece, "metadata": metadata}
            records.append(validate_chunk_record(record).to_record())
    return records


def chunk_documents(
    documents: list[LoadedDocument],
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    min_chunk_chars: int = 80,
    category: str | None = None,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    for document in documents:
        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_chars=min_chunk_chars,
            category=category,
        )
        logger.info(
            "Chunked %s: %s pages -> %s chunks",
            document.source_name,
            len(document.pages),
            len(chunks),
        )
        all_chunks.extend(chunks)
    return all_chunks
