"""Dense retrieval through Pinecone and LangChain's native integration."""
from __future__ import annotations

import logging
from typing import Any

from config import Settings, settings
from retrieval.models import (
    RetrievalError,
    RetrievalUnavailableError,
    chunk_id_from_metadata,
    normalise_metadata,
    result_from_document,
)
from services.pinecone_client import (
    IndexContractError,
    PineconeUnavailableError,
    get_vector_store,
    verify_index_contract,
)

logger = logging.getLogger(__name__)


class DenseRetriever:
    def __init__(self, cfg: Settings | None = None, vector_store: Any | None = None) -> None:
        self.cfg = cfg or settings
        self._vector_store = vector_store
        self._contract_checked = False

    def _store(self) -> Any:
        if self._vector_store is None:
            try:
                if not self._contract_checked:
                    verify_index_contract(cfg=self.cfg)
                    self._contract_checked = True
                self._vector_store = get_vector_store(self.cfg)
            except (IndexContractError, PineconeUnavailableError) as exc:
                raise RetrievalUnavailableError(str(exc)) from exc
        return self._vector_store

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            logger.warning("Dense retrieval called with an empty query")
            return []
        top_k = top_k or self.cfg.dense_top_k
        try:
            store = self._store()
            search_kwargs: dict[str, Any] = {"k": top_k}
            if filters:
                search_kwargs["filter"] = filters
            retriever = store.as_retriever(search_type="similarity", search_kwargs=search_kwargs)
            documents = retriever.invoke(query)
        except RetrievalUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Dense retrieval failed")
            raise RetrievalUnavailableError(f"Dense retrieval failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        for rank, document in enumerate(documents, start=1):
            text = document.page_content or ""
            metadata = normalise_metadata(getattr(document, "metadata", None))
            page = metadata.get("page_number")
            try:
                page = int(page) if page is not None else None
            except (TypeError, ValueError):
                page = None
            chunk_id = chunk_id_from_metadata(
                metadata,
                text,
                str(metadata.get("source_name") or "Unknown source"),
                page,
            )
            results.append(
                result_from_document(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=metadata,
                    retrieval_rank=rank,
                    retriever="dense",
                ).model_dump()
            )
        logger.info("Dense retrieval returned %s chunks", len(results))
        return results
