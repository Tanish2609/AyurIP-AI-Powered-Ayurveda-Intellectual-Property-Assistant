"""Central application configuration.

All configuration is environment-driven. Secrets are never logged or exposed
through the API. Playbook: copy ``.env.example`` to ``.env`` and fill it in.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent

# Dimensions of the embedding models that Pinecone hosts through its inference
# API.  The dimension is part of the index contract and must never be guessed
# at retrieval time.
KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "multilingual-e5-large": 1024,
    "llama-text-embed-v2": 1024,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AYURIP"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # ------------------------------------------------------------------ LLM
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # ------------------------------------------------------------- Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "ayurip"
    pinecone_namespace: str = "ayurip-kb"
    pinecone_embed_model: str = "multilingual-e5-large"
    # Optional override. For unknown models it is mandatory.
    pinecone_embed_dimension: int | None = None
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_metric: Literal["cosine", "dotproduct", "euclidean"] = "cosine"

    # ---------------------------------------------------------------- Tavily
    tavily_api_key: str = ""
    tavily_max_results: int = 5
    tavily_search_depth: Literal["basic", "advanced"] = "basic"
    tavily_timeout_seconds: float = 20.0

    # ---------------------------------------------------------------- Storage
    database_url: str = "sqlite:///./ayurip.db"

    # ---------------------------------------------------------------- Data
    data_dir: Path = ROOT_DIR / "data"
    chunk_size: int = 1200
    chunk_overlap: int = 200
    min_chunk_chars: int = 80
    ingestion_batch_size: int = 50
    # Optional category applied to every document ingested in one run. Only set
    # this when the operator actually knows the classification.
    ingestion_category: str | None = None

    # ------------------------------------------------------------- Retrieval
    dense_top_k: int = 30
    bm25_top_k: int = 30
    retrieval_top_k: int = 20
    rrf_k: int = 60
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 20
    rerank_top_n: int = 5

    # -------------------------------------------------------------- Workflow
    max_verification_retries: int = 2
    enable_web_search: bool = True
    web_search_fallback: bool = True
    web_search_trigger: Literal["insufficient_only", "insufficient_or_current"] = (
        "insufficient_or_current"
    )

    # ------------------------------------------------------------------ API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:8000"

    @field_validator("pinecone_embed_dimension", mode="before")
    @classmethod
    def _empty_dimension_to_none(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @field_validator("ingestion_category", mode="before")
    @classmethod
    def _empty_category_to_none(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, value: int, info) -> int:
        size = info.data.get("chunk_size", 1200)
        if value < 0 or value >= size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunks_path(self) -> Path:
        return self.processed_data_dir / "chunks.jsonl"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def manifest_path(self) -> Path:
        return self.processed_data_dir / "index_manifest.json"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def bm25_corpus_path(self) -> Path:
        return self.processed_data_dir / "bm25_corpus.jsonl"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def embedding_dimension(self) -> int:
        if self.pinecone_embed_dimension is not None:
            return self.pinecone_embed_dimension
        known = KNOWN_EMBEDDING_DIMENSIONS.get(self.pinecone_embed_model)
        if known is None:
            raise ValueError(
                f"Unknown embedding model '{self.pinecone_embed_model}'. "
                "Set PINECONE_EMBED_DIMENSION explicitly so the Pinecone index "
                "contract can be verified."
            )
        return known

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def pinecone_configured(self) -> bool:
        return bool(self.pinecone_api_key.strip())

    @property
    def tavily_configured(self) -> bool:
        return bool(self.tavily_api_key.strip())

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    def ensure_data_dirs(self) -> None:
        for path in (self.data_dir, self.raw_data_dir, self.processed_data_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    return settings


settings = get_settings()
