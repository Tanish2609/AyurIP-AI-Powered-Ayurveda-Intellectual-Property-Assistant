"""Single source of truth for the Pinecone connection and index contract.

The embedding model, vector dimension and index configuration are a contract.
Ingestion and retrieval both go through this module, and both fail loudly when
the contract cannot be verified. This module never deletes or recreates an
existing index.
"""
from __future__ import annotations

import json
import logging
import time
from functools import lru_cache
from typing import Any

from config import Settings, settings

logger = logging.getLogger(__name__)


class PineconeUnavailableError(RuntimeError):
    """Pinecone is not configured or cannot be reached."""


class IndexContractError(RuntimeError):
    """The index does not match the configured embedding contract."""


class IndexMissingError(IndexContractError):
    """The configured index does not exist."""


def _require_api_key(cfg: Settings) -> None:
    if not cfg.pinecone_configured:
        raise PineconeUnavailableError(
            "PINECONE_API_KEY is not configured. Retrieval and ingestion require it."
        )


@lru_cache(maxsize=4)
def _pinecone_client(api_key: str):
    try:
        from pinecone import Pinecone

        return Pinecone(api_key=api_key)
    except Exception as exc:
        logger.exception("Could not initialise Pinecone client")
        raise PineconeUnavailableError(f"Could not initialise Pinecone: {exc}") from exc


def get_pinecone(cfg: Settings | None = None):
    cfg = cfg or settings
    _require_api_key(cfg)
    # Cache on the primitive key: Settings (a Pydantic model) is not hashable.
    return _pinecone_client(cfg.pinecone_api_key)


def index_exists(cfg: Settings | None = None) -> bool:
    cfg = cfg or settings
    pc = get_pinecone(cfg)
    try:
        return bool(pc.has_index(cfg.pinecone_index_name))
    except Exception as exc:
        logger.exception("Failed to check Pinecone index existence")
        raise PineconeUnavailableError(f"Could not query Pinecone: {exc}") from exc


def describe_index(cfg: Settings | None = None) -> dict[str, Any]:
    cfg = cfg or settings
    pc = get_pinecone(cfg)
    try:
        info = pc.describe_index(cfg.pinecone_index_name)
    except Exception as exc:
        logger.exception("Failed to describe Pinecone index")
        raise PineconeUnavailableError(f"Could not describe index: {exc}") from exc
    return {
        "name": info.name,
        "dimension": int(info.dimension),
        "metric": getattr(info, "metric", None),
        "host": getattr(info, "host", None),
        "status": str(getattr(info, "status", "")),
    }


def _wait_until_ready(name: str, cfg: Settings, timeout_seconds: int = 90) -> None:
    pc = get_pinecone(cfg)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            info = pc.describe_index(name)
            status = getattr(info, "status", None)
            if status is None:
                return
            ready = getattr(status, "ready", None)
            if ready is not None:
                if bool(ready):
                    return
            elif isinstance(status, dict):
                if bool(status.get("ready")) or str(status.get("state", "")).lower() in {
                    "ready",
                    "initialized",
                }:
                    return
            elif str(status).lower() in {"ready", "ready ", "true"}:
                return
        except Exception:
            logger.debug("Index %s not ready yet", name, exc_info=True)
        time.sleep(2)
    logger.warning("Index %s did not report ready within %ss; continuing", name, timeout_seconds)


def create_index_if_missing(cfg: Settings | None = None) -> dict[str, Any]:
    """Create the index only when it does not exist. Never touches an existing one."""
    cfg = cfg or settings
    if index_exists(cfg):
        return describe_index(cfg)
    from pinecone import ServerlessSpec

    dimension = cfg.embedding_dimension
    logger.info(
        "Creating Pinecone index '%s' dimension=%s metric=%s model=%s",
        cfg.pinecone_index_name,
        dimension,
        cfg.pinecone_metric,
        cfg.pinecone_embed_model,
    )
    try:
        get_pinecone(cfg).create_index(
            name=cfg.pinecone_index_name,
            dimension=dimension,
            metric=cfg.pinecone_metric,
            spec=ServerlessSpec(cloud=cfg.pinecone_cloud, region=cfg.pinecone_region),
        )
    except Exception as exc:
        logger.exception("Pinecone index creation failed")
        raise PineconeUnavailableError(f"Could not create index: {exc}") from exc
    _wait_until_ready(cfg.pinecone_index_name, cfg)
    return describe_index(cfg)


def verify_index_contract(
    *,
    cfg: Settings | None = None,
    require_manifest: bool = True,
) -> dict[str, Any]:
    """Verify dimension, metric and (when available) the ingestion manifest.

    Raises:
        IndexMissingError: index absent.
        IndexContractError: dimension/model mismatch or unverifiable contract.
    """
    cfg = cfg or settings
    if not index_exists(cfg):
        raise IndexMissingError(
            f"Pinecone index '{cfg.pinecone_index_name}' does not exist. Run the "
            "ingestion build command to create and populate it."
        )
    info = describe_index(cfg)
    expected_dim = cfg.embedding_dimension
    if info["dimension"] != expected_dim:
        raise IndexContractError(
            f"Index '{info['name']}' has dimension {info['dimension']} but "
            f"PINECONE_EMBED_MODEL='{cfg.pinecone_embed_model}' requires {expected_dim}. "
            "Refusing to query with mismatched embeddings. Either configure the original "
            "embedding model/dimension or perform a safe re-index into a NEW index "
            "(see README: Embedding/index migration)."
        )
    if info["metric"] and info["metric"].lower() != cfg.pinecone_metric.lower():
        logger.warning(
            "Index metric is %s but PINECONE_METRIC is %s; scores may not be comparable",
            info["metric"],
            cfg.pinecone_metric,
        )

    manifest_checked = False
    if require_manifest:
        if cfg.manifest_path.exists():
            try:
                manifest = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise IndexContractError(
                    f"Index manifest at {cfg.manifest_path} is unreadable: {exc}"
                ) from exc
            manifest_model = manifest.get("embedding_model")
            manifest_dim = manifest.get("dimension")
            if manifest_model and manifest_model != cfg.pinecone_embed_model:
                raise IndexContractError(
                    f"Ingestion manifest was built with embedding model '{manifest_model}' "
                    f"but PINECONE_EMBED_MODEL is '{cfg.pinecone_embed_model}'. "
                    "Run a safe re-index into a new index; do not mix embeddings."
                )
            if manifest_dim is not None and int(manifest_dim) != expected_dim:
                raise IndexContractError(
                    f"Ingestion manifest dimension {manifest_dim} != configured {expected_dim}."
                )
            manifest_checked = True
        else:
            logger.warning(
                "No ingestion manifest at %s. Index dimension was verified, but the "
                "embedding model cannot be independently confirmed. Ensure "
                "PINECONE_EMBED_MODEL matches the model used to populate this index.",
                cfg.manifest_path,
            )
    return {
        **info,
        "embedding_model": cfg.pinecone_embed_model,
        "embedding_dimension": expected_dim,
        "manifest_checked": manifest_checked,
    }


@lru_cache(maxsize=8)
def _embeddings(api_key: str, model: str, dimension: int):
    try:
        from langchain_pinecone import PineconeEmbeddings

        return PineconeEmbeddings(
            model=model,
            dimension=dimension,
            pinecone_api_key=api_key,
        )
    except Exception as exc:
        logger.exception("Could not initialise PineconeEmbeddings")
        raise PineconeUnavailableError(f"Could not initialise embeddings: {exc}") from exc


def get_embeddings(cfg: Settings | None = None):
    cfg = cfg or settings
    _require_api_key(cfg)
    return _embeddings(
        cfg.pinecone_api_key,
        cfg.pinecone_embed_model,
        cfg.embedding_dimension,
    )


def get_index(cfg: Settings | None = None):
    cfg = cfg or settings
    _require_api_key(cfg)
    try:
        return _index(cfg.pinecone_api_key, cfg.pinecone_index_name)
    except Exception as exc:
        logger.exception("Could not open Pinecone index")
        raise PineconeUnavailableError(f"Could not open index: {exc}") from exc


@lru_cache(maxsize=8)
def _index(api_key: str, name: str):
    return _pinecone_client(api_key).Index(name)


@lru_cache(maxsize=8)
def _vector_store(
    api_key: str,
    index_name: str,
    namespace: str,
    model: str,
    dimension: int,
):
    from langchain_pinecone import PineconeVectorStore

    return PineconeVectorStore(
        index=_index(api_key, index_name),
        embedding=_embeddings(api_key, model, dimension),
        namespace=namespace,
        text_key="text",
    )


def get_vector_store(cfg: Settings | None = None):
    cfg = cfg or settings
    _require_api_key(cfg)
    try:
        return _vector_store(
            cfg.pinecone_api_key,
            cfg.pinecone_index_name,
            cfg.pinecone_namespace,
            cfg.pinecone_embed_model,
            cfg.embedding_dimension,
        )
    except (PineconeUnavailableError, IndexContractError):
        raise
    except Exception as exc:
        logger.exception("Could not initialise PineconeVectorStore")
        raise PineconeUnavailableError(f"Could not initialise vector store: {exc}") from exc


def pinecone_health(cfg: Settings | None = None) -> dict[str, Any]:
    """Non-sensitive health summary. Never raises."""
    cfg = cfg or settings
    if not cfg.pinecone_configured:
        return {"configured": False, "reachable": False, "detail": "PINECONE_API_KEY missing"}
    try:
        expected_dimension = cfg.embedding_dimension
    except ValueError as exc:
        return {
            "configured": True,
            "reachable": False,
            "detail": f"Embedding configuration invalid: {exc}",
        }
    try:
        pc = get_pinecone(cfg)
        exists = bool(pc.has_index(cfg.pinecone_index_name))
        if not exists:
            return {
                "configured": True,
                "reachable": True,
                "index_exists": False,
                "index_name": cfg.pinecone_index_name,
            }
        info = describe_index(cfg)
        return {
            "configured": True,
            "reachable": True,
            "index_exists": True,
            "index_name": cfg.pinecone_index_name,
            "dimension": info["dimension"],
            "expected_dimension": expected_dimension,
            "embedding_model": cfg.pinecone_embed_model,
            "contract_ok": info["dimension"] == expected_dimension,
        }
    except Exception as exc:
        logger.warning("Pinecone health check failed: %s", exc)
        return {
            "configured": True,
            "reachable": False,
            "detail": "Pinecone request failed; see server logs",
        }
