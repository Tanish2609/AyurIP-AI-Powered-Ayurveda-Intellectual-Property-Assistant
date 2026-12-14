"""Build/update the AYURIP Pinecone index from raw documents.

Usage:
    python -m ingestion.build_index --input data/raw
    python -m ingestion.build_index --input data/raw --full
    python -m ingestion.build_index --input data/raw --no-create-index

Guarantees:
- Never deletes or recreates an existing Pinecone index.
- Refuses to run when the index dimension or manifest embedding model conflicts
  with configuration.
- Content-addressed chunk IDs prevent duplicate indexing.
- Incremental mode upserts the current chunks for a changed source, verifies the
  new vectors are queryable, then deletes its superseded IDs, so a failed write
  never removes retrievable data first.
- Sources deleted from the configured raw directory are pruned; `--input` on a
  subset never prunes sources outside that subset.
- The chunk corpus written to data/processed/chunks.jsonl is also the BM25
  corpus, so dense and sparse retrieval share exactly the same chunks.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings
from ingestion.chunker import chunk_documents
from ingestion.embedder import Embedder, EmbeddingError
from ingestion.loader import load_directory, load_file
from ingestion.metadata import pinecone_metadata
from services.pinecone_client import (
    IndexContractError,
    PineconeUnavailableError,
    create_index_if_missing,
    get_index,
    verify_index_contract,
)

logger = logging.getLogger("ayurip.ingestion")


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise IndexContractError(f"Existing manifest is unreadable: {exc}") from exc


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _dedupe_chunks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for record in records:
        chunk_id = record["chunk_id"]
        if chunk_id in seen:
            if seen[chunk_id]["text"] != record["text"]:
                logger.warning("Chunk ID collision with different text: %s", chunk_id)
            continue
        seen[chunk_id] = record
    return list(seen.values())


def _manifest_sources(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Return {source_id: {chunk_id: content_hash}} from older/newer manifests."""
    out: dict[str, dict[str, str]] = {}
    for source_id, entry in (manifest.get("sources") or {}).items():
        chunks = entry.get("chunks") if isinstance(entry, dict) else None
        if isinstance(chunks, dict):
            out[source_id] = {str(k): str(v) for k, v in chunks.items()}
        elif isinstance(entry, dict):
            # tolerate a simple {chunk_id: hash} shape
            out[source_id] = {str(k): str(v) for k, v in entry.items()}
    return out


def _group_by_source(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        source_id = record["metadata"]["source_id"]
        grouped.setdefault(source_id, []).append(record)
    return grouped


def _batch(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _probe_index(index: Any, embedder: Embedder, record: dict[str, Any]) -> bool:
    """Embed a real chunk and query it back. This proves the vectors are both
    stored and retrievable with the configured query embedding path."""
    vector = embedder.embed_query(record["text"])
    target = record["chunk_id"]
    for attempt in range(3):
        try:
            response = index.query(
                vector=vector,
                top_k=1,
                include_metadata=True,
                namespace=settings.pinecone_namespace,
            )
        except Exception as exc:
            logger.warning("Index probe query failed (attempt %s): %s", attempt + 1, exc)
            time.sleep(1.5)
            continue
        if isinstance(response, dict):
            matches = response.get("matches") or []
            matched_id = matches[0].get("id") if matches else None
        else:
            matches = getattr(response, "matches", None) or []
            matched_id = getattr(matches[0], "id", None) if matches else None
        if matched_id == target:
            return True
        logger.warning(
            "Index probe returned %s instead of %s (attempt %s)",
            matched_id,
            target,
            attempt + 1,
        )
        time.sleep(1.5)
    return False


def plan_incremental(
    existing_sources: dict[str, dict[str, str]],
    grouped: dict[str, list[dict[str, Any]]],
    *,
    full: bool,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Return (stale_ids_to_delete, records_to_upsert, skipped_source_ids)."""
    to_delete: list[str] = []
    to_upsert: list[dict[str, Any]] = []
    skipped_sources: list[str] = []
    for source_id, source_records in grouped.items():
        new_map = {r["chunk_id"]: r["metadata"]["content_hash"] for r in source_records}
        old_map = existing_sources.get(source_id, {})
        if not full and old_map == new_map:
            skipped_sources.append(source_id)
            continue
        to_delete.extend(chunk_id for chunk_id in old_map if chunk_id not in new_map)
        to_upsert.extend(source_records)
    return to_delete, to_upsert, skipped_sources


def removed_source_chunk_ids(
    existing_sources: dict[str, dict[str, str]],
    grouped: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], list[str]]:
    """Sources present in the manifest but absent from this input, with their IDs."""
    removed = sorted(set(existing_sources) - set(grouped))
    chunk_ids = sorted(
        chunk_id for source_id in removed for chunk_id in existing_sources[source_id]
    )
    return removed, chunk_ids


def build_index(
    *,
    input_dir: Path | None = None,
    pdf_path: Path | None = None,
    full: bool = False,
    create_index: bool = True,
    batch_size: int | None = None,
    dry_run: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    settings.ensure_data_dirs()
    if input_dir is not None and pdf_path is not None:
        raise ValueError("Provide either input_dir or pdf_path, not both")
    input_dir = input_dir or settings.raw_data_dir
    batch_size = batch_size or settings.ingestion_batch_size

    if pdf_path is not None:
        logger.info("Loading curated knowledge-base PDF from %s", pdf_path)
        document = load_file(pdf_path)
        documents, load_errors = [document], document.errors
    else:
        logger.info("Loading documents from %s", input_dir)
        documents, load_errors = load_directory(input_dir)
    if not documents:
        raise RuntimeError(f"No supported documents found in {input_dir}")
    for err in load_errors:
        logger.error("Load error: %s", err)

    total_pages = sum(len(d.pages) for d in documents)
    logger.info("Loaded %s documents / %s pages", len(documents), total_pages)

    records = chunk_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        min_chunk_chars=settings.min_chunk_chars,
        category=settings.ingestion_category,
    )
    records = _dedupe_chunks(records)
    logger.info("Produced %s validated chunks", len(records))

    summary: dict[str, Any] = {
        "documents": len(documents),
        "pages": total_pages,
        "chunks": len(records),
        "load_errors": load_errors,
        "dry_run": dry_run,
    }
    if dry_run:
        write_jsonl(records, settings.chunks_path)
        logger.info("Wrote chunk corpus to %s", settings.chunks_path)
        return summary
    if not records:
        raise RuntimeError(
            "No chunks were produced. The documents may be scanned images or empty; "
            "OCR is not implemented."
        )

    # ---------------------------------------------------------- index contract
    if create_index:
        info = create_index_if_missing()
    else:
        from services.pinecone_client import describe_index, index_exists

        if not index_exists():
            raise IndexContractError(
                f"Index '{settings.pinecone_index_name}' does not exist and "
                "--no-create-index was requested"
            )
        info = describe_index()
    logger.info("Pinecone index: %s", info)
    contract = verify_index_contract(require_manifest=True)
    logger.info("Index contract verified: %s", contract)

    existing_manifest = read_manifest(settings.manifest_path)
    existing_sources = _manifest_sources(existing_manifest)
    grouped = _group_by_source(records)

    # Decide what to upload and which superseded vectors to remove.
    to_delete, to_upsert, skipped_sources = plan_incremental(
        existing_sources, grouped, full=full
    )

    # A document deleted from data/raw must also disappear from dense results.
    # Only prune when the input is the configured raw directory: --input may
    # intentionally point at a subset, and pruning then would be destructive.
    removed_sources, removed_ids = removed_source_chunk_ids(existing_sources, grouped)
    pruned_sources: list[str] = []
    if removed_sources:
        if pdf_path is None and Path(input_dir).resolve() == settings.raw_data_dir.resolve():
            to_delete.extend(removed_ids)
            pruned_sources = removed_sources
            logger.info(
                "Pruning %s sources no longer present in %s", len(removed_sources), input_dir
            )
        else:
            logger.warning(
                "Manifest contains %s sources absent from %s; not pruning because "
                "this input directory is not the configured raw data directory",
                len(removed_sources),
                input_dir,
            )

    summary.update(
        {
            "sources_changed": len(grouped) - len(skipped_sources),
            "sources_skipped": len(skipped_sources),
            "sources_removed": len(pruned_sources),
            "chunks_to_upsert": len(to_upsert),
            "stale_ids_to_delete": len(to_delete),
        }
    )
    logger.info(
        "Incremental plan: %s sources changed, %s skipped, %s chunks to upsert, "
        "%s stale vectors to delete",
        summary["sources_changed"],
        summary["sources_skipped"],
        len(to_upsert),
        len(to_delete),
    )

    index = get_index()

    if to_upsert:
        embedder = Embedder()
        logger.info(
            "Embedding with model=%s dimension=%s",
            embedder.contract.model,
            embedder.contract.dimension,
        )
        for batch_number, batch in enumerate(_batch(to_upsert, batch_size), start=1):
            texts = [record["text"] for record in batch]
            try:
                vectors = embedder.embed_documents(texts)
            except EmbeddingError as exc:
                logger.error(
                    "Embedding failed for batch %s (ids: %s)",
                    batch_number,
                    [r["chunk_id"] for r in batch],
                )
                raise
            payload = []
            for record, vector in zip(batch, vectors, strict=True):
                metadata = pinecone_metadata(record)
                metadata["text"] = record["text"]
                payload.append(
                    {
                        "id": record["chunk_id"],
                        "values": vector,
                        "metadata": metadata,
                    }
                )
            try:
                index.upsert(vectors=payload, namespace=settings.pinecone_namespace)
            except Exception as exc:
                logger.exception(
                    "Pinecone upsert failed for batch %s (ids: %s)",
                    batch_number,
                    [r["chunk_id"] for r in batch],
                )
                raise PineconeUnavailableError(f"Pinecone upsert failed: {exc}") from exc
            logger.info(
                "Upserted batch %s: %s/%s chunks", batch_number, min(batch_number * batch_size, len(to_upsert)), len(to_upsert)
            )

    # Verify that newly written vectors are queryable before deleting anything
    # old. Pinecone serverless is eventually consistent, so deleting first could
    # leave a transient gap where neither the old nor the new content is found.
    if verify:
        probe_record = to_upsert[0] if to_upsert else records[0]
        embedder = Embedder()
        logger.info("Probing index with chunk %s", probe_record["chunk_id"])
        if not _probe_index(index, embedder, probe_record):
            raise RuntimeError(
                "Index verification failed: the indexed chunk was not returned by a "
                "query. Vectors may not be queryable yet; rerun the build command."
            )
        summary["verified"] = True
        summary["probe_chunk_id"] = probe_record["chunk_id"]
        logger.info("Index probe succeeded for %s", probe_record["chunk_id"])

    # Delete superseded/removed IDs only after every new vector is safely
    # upserted and verified, so a failed write leaves previous data retrievable.
    for id_batch in _batch(to_delete, 500):
        try:
            index.delete(ids=id_batch, namespace=settings.pinecone_namespace)
            logger.info("Deleted %s superseded vectors", len(id_batch))
        except Exception as exc:
            logger.exception("Failed to delete stale vectors")
            raise PineconeUnavailableError(f"Stale vector deletion failed: {exc}") from exc

    # Publish the local corpus only after the index write and probe succeed, so
    # successful builds leave dense and sparse retrieval on the same chunk set.
    write_jsonl(records, settings.chunks_path)
    logger.info("Wrote chunk corpus to %s", settings.chunks_path)

    # Manifest represents the current corpus, not just the uploaded subset.
    manifest_sources: dict[str, Any] = {}
    for source_id, source_records in grouped.items():
        manifest_sources[source_id] = {
            "source_name": source_records[0]["metadata"]["source_name"],
            "chunks": {
                r["chunk_id"]: r["metadata"]["content_hash"] for r in source_records
            },
        }
    manifest = {
        "index_name": settings.pinecone_index_name,
        "namespace": settings.pinecone_namespace,
        "embedding_model": settings.pinecone_embed_model,
        "dimension": settings.embedding_dimension,
        "metric": settings.pinecone_metric,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "sources": manifest_sources,
        "total_chunks": len(records),
    }
    write_manifest(settings.manifest_path, manifest)
    logger.info("Wrote index manifest to %s", settings.manifest_path)
    summary["embedding_model"] = settings.pinecone_embed_model
    summary["dimension"] = settings.embedding_dimension
    summary["manifest"] = str(settings.manifest_path)
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or update the AYURIP Pinecone index")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Directory of PDF/TXT/Markdown files (default: data/raw)",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Ingest one curated knowledge-base PDF with fact-ID-aware chunking",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Re-embed every chunk instead of incremental upserts",
    )
    parser.add_argument(
        "--no-create-index",
        action="store_true",
        help="Fail if the configured index does not exist instead of creating it",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Load and chunk only")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the post-upsert query probe that proves vectors are retrievable",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging(settings.log_level)
    args = _parse_args(argv)
    try:
        summary = build_index(
            input_dir=args.input,
            pdf_path=args.pdf,
            full=args.full,
            create_index=not args.no_create_index,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            verify=not args.no_verify,
        )
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
