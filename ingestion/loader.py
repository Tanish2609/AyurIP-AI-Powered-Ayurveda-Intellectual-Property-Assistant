"""Extract normalised pages from PDF, TXT and Markdown files.

Extraction failures are returned to the caller, never silently dropped.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown"}


@dataclass
class LoadedPage:
    source_id: str
    source_name: str
    page_number: int
    text: str


@dataclass
class LoadedDocument:
    source_id: str
    source_name: str
    source_path: Path
    title: str
    pages: list[LoadedPage] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _normalise_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Normalise unicode spaces and strip NULs that break some vector stores.
    text = text.replace("\x00", " ").replace("\u00a0", " ")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _pdf_pages(path: Path, source_id: str, source_name: str) -> tuple[list[LoadedPage], list[str], str]:
    import pymupdf

    pages: list[LoadedPage] = []
    errors: list[str] = []
    title = path.stem.replace("-", " ").replace("_", " ").strip()
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc

    try:
        metadata = document.metadata or {}
        if metadata.get("title"):
            title = str(metadata["title"]).strip() or title
        if document.page_count == 0:
            errors.append(f"{source_name}: PDF has no pages")
        for index in range(document.page_count):
            page_number = index + 1
            try:
                page = document.load_page(index)
                text = _normalise_text(page.get_text("text"))
            except Exception as exc:
                errors.append(f"{source_name} page {page_number}: extraction failed: {exc}")
                text = ""
            if not text:
                errors.append(f"{source_name} page {page_number}: no extractable text (scanned page?)")
            pages.append(
                LoadedPage(
                    source_id=source_id,
                    source_name=source_name,
                    page_number=page_number,
                    text=text,
                )
            )
    finally:
        document.close()
    return pages, errors, title


def _text_pages(path: Path, source_id: str, source_name: str) -> tuple[list[LoadedPage], list[str], str]:
    errors: list[str] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="utf-8", errors="replace")
        errors.append(f"{source_name}: file was not valid UTF-8; replacement characters used")
    except Exception as exc:
        raise ValueError(f"Could not read text file: {exc}") from exc

    text = _normalise_text(raw)
    title = path.stem.replace("-", " ").replace("_", " ").strip()
    if path.suffix.lower() in {".md", ".markdown"}:
        for line in text.splitlines():
            if line.startswith("#"):
                title = line.lstrip("#").strip() or title
                break
    if not text:
        errors.append(f"{source_name}: file is empty")
    # Plain text files have no reliable page boundaries. Page 1 is factual.
    return [LoadedPage(source_id, source_name, 1, text)], errors, title


def load_file(path: Path, *, source_key: str | None = None) -> LoadedDocument:
    """Load one supported file. Raises ValueError for unsupported/unreadable files.

    ``source_key`` identifies the document stably (the relative path when loaded
    from a directory). It defaults to the filename for direct calls.
    """
    from ingestion.metadata import stable_source_id

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")
    source_name = path.name
    source_id = stable_source_id(source_key or path.name)
    if suffix == ".pdf":
        pages, errors, title = _pdf_pages(path, source_id, source_name)
    else:
        pages, errors, title = _text_pages(path, source_id, source_name)
    for err in errors:
        logger.warning(err)
    return LoadedDocument(
        source_id=source_id,
        source_name=source_name,
        source_path=path,
        title=title or path.stem,
        pages=pages,
        errors=errors,
    )


def load_pdf(pdf_path: str | Path) -> list[dict[str, object]]:
    """Load one PDF as page-aware dictionaries.

    This compatibility helper preserves the simple interface used by the
    supplied AYURIP knowledge-base ingestion scripts while delegating to the
    application's normalised loader.
    """
    document = load_file(Path(pdf_path))
    if document.source_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {document.source_path}")
    return [
        {
            "page_number": page.page_number,
            "text": page.text,
            "source_file": document.source_name,
        }
        for page in document.pages
        if page.text
    ]


def iter_source_files(raw_dir: Path, recursive: bool = True) -> list[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {raw_dir}")
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in raw_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files)


def load_directory(
    raw_dir: Path, recursive: bool = True
) -> tuple[list[LoadedDocument], list[str]]:
    """Load every supported file. One bad file does not stop the batch."""
    documents: list[LoadedDocument] = []
    errors: list[str] = []
    files = iter_source_files(raw_dir, recursive=recursive)
    if not files:
        logger.warning("No supported files found in %s", raw_dir)
    for path in files:
        try:
            try:
                source_key = path.relative_to(raw_dir).as_posix()
            except ValueError:
                source_key = path.name
            document = load_file(path, source_key=source_key)
            documents.append(document)
            # Extraction warnings (blank pages, encoding repairs) belong in the
            # caller's report as well, not only in per-document state.
            errors.extend(document.errors)
        except Exception as exc:
            logger.exception("Failed to load %s", path)
            errors.append(f"{path.name}: {exc}")
    return documents, errors
