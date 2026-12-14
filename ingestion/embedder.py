"""Embedding generation, isolated from loading and chunking.

The embedding model comes from configuration through the shared Pinecone
contract module. Every vector is dimension-checked before it reaches Pinecone.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from config import Settings, settings
from services.pinecone_client import get_embeddings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingContract:
    model: str
    dimension: int


class Embedder:
    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.contract = EmbeddingContract(
            model=self.cfg.pinecone_embed_model,
            dimension=self.cfg.embedding_dimension,
        )
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = get_embeddings(self.cfg)
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("Refusing to embed empty text")
        try:
            vectors = self.client.embed_documents(texts)
        except Exception as exc:
            logger.exception("Document embedding failed")
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc
        self._validate(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query")
        try:
            vector = self.client.embed_query(text)
        except Exception as exc:
            logger.exception("Query embedding failed")
            raise EmbeddingError(f"Query embedding failed: {exc}") from exc
        if len(vector) != self.contract.dimension:
            raise EmbeddingError(
                f"Query embedding dimension {len(vector)} != configured "
                f"{self.contract.dimension}"
            )
        return vector

    def _validate(self, vectors: list[list[float]]) -> None:
        for index, vector in enumerate(vectors):
            if len(vector) != self.contract.dimension:
                raise EmbeddingError(
                    f"Embedding {index} has dimension {len(vector)} but the index "
                    f"contract requires {self.contract.dimension} ({self.contract.model})"
                )
