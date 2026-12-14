from __future__ import annotations

import json
from pathlib import Path

import pytest

import services.pinecone_client as pc
from config import Settings
from services.pinecone_client import IndexContractError, IndexMissingError, verify_index_contract


def _cfg(tmp_path: Path, **overrides) -> Settings:
    values = {
        "pinecone_api_key": "test-key",
        "pinecone_index_name": "test-index",
        "data_dir": tmp_path,
    }
    values.update(overrides)
    return Settings(**values)


def test_dimension_mismatch_is_rejected(monkeypatch, tmp_path: Path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(pc, "index_exists", lambda cfg=None: True)
    monkeypatch.setattr(
        pc,
        "describe_index",
        lambda cfg=None: {"name": "test-index", "dimension": 384, "metric": "cosine"},
    )
    with pytest.raises(IndexContractError, match="dimension 384"):
        verify_index_contract(cfg=cfg, require_manifest=False)


def test_missing_index_is_reported(monkeypatch, tmp_path: Path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(pc, "index_exists", lambda cfg=None: False)
    with pytest.raises(IndexMissingError, match="does not exist"):
        verify_index_contract(cfg=cfg, require_manifest=False)


def test_manifest_model_mismatch_is_rejected(monkeypatch, tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(
        json.dumps({"embedding_model": "multilingual-e5-large", "dimension": 1024}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pc, "index_exists", lambda cfg=None: True)
    monkeypatch.setattr(
        pc,
        "describe_index",
        lambda cfg=None: {"name": "test-index", "dimension": 1024, "metric": "cosine"},
    )
    other = _cfg(tmp_path, pinecone_embed_dimension=1024)
    # Force a different configured model while keeping the same dimension.
    object.__setattr__(other, "pinecone_embed_model", "multilingual-e5-large")
    other_manifest = other.manifest_path
    other_manifest.write_text(
        json.dumps({"embedding_model": "some-other-model", "dimension": 1024}),
        encoding="utf-8",
    )
    with pytest.raises(IndexContractError, match="built with embedding model"):
        verify_index_contract(cfg=other, require_manifest=True)


def test_contract_passes_with_matching_dimension_and_manifest(monkeypatch, tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(
        json.dumps({"embedding_model": "multilingual-e5-large", "dimension": 1024}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pc, "index_exists", lambda cfg=None: True)
    monkeypatch.setattr(
        pc,
        "describe_index",
        lambda cfg=None: {"name": "test-index", "dimension": 1024, "metric": "cosine"},
    )
    result = verify_index_contract(cfg=cfg, require_manifest=True)
    assert result["manifest_checked"] is True
    assert result["dimension"] == 1024


def test_existing_index_is_never_recreated(monkeypatch, tmp_path: Path):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(pc, "index_exists", lambda cfg=None: True)
    monkeypatch.setattr(
        pc,
        "describe_index",
        lambda cfg=None: {"name": "test-index", "dimension": 1024, "metric": "cosine"},
    )
    called = {"create": False}

    def fail_create(cfg=None):
        called["create"] = True
        raise AssertionError("create_index must not be called for an existing index")

    monkeypatch.setattr(pc, "get_pinecone", fail_create)
    result = pc.create_index_if_missing(cfg)
    assert result["dimension"] == 1024
    assert called["create"] is False


def test_cached_helpers_accept_settings_instances(monkeypatch, tmp_path: Path):
    """Settings is a Pydantic model and therefore unhashable; caches must key on
    primitives, otherwise every real retrieval fails before reaching Pinecone."""
    cfg = _cfg(tmp_path)
    client = object()
    embeddings = object()
    store = object()
    monkeypatch.setattr(pc, "_pinecone_client", lambda api_key: client)
    monkeypatch.setattr(pc, "_embeddings", lambda *args: embeddings)
    monkeypatch.setattr(pc, "_vector_store", lambda *args: store)
    assert pc.get_pinecone(cfg) is client
    assert pc.get_embeddings(cfg) is embeddings
    assert pc.get_vector_store(cfg) is store
