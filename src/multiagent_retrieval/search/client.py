"""Thin wrapper around `azure.search.documents.SearchClient`.

Encapsulates per-`CategoryConfig` request construction so the pipeline only
deals with high-level intent, not Azure AI Search request shape.
"""

from __future__ import annotations

from typing import Any, Protocol

from ..categories import CategoryConfig
from ..config import SearchFields, Settings
from ..models import (
    RetrievedDoc,
    SearchRequestRecord,
    SearchResultRecord,
)


class _SearchClientLike(Protocol):
    def search(self, *args: Any, **kwargs: Any) -> Any: ...


class CategoryRoutedSearch:
    """Executes an Azure AI Search request shaped by a `CategoryConfig`."""

    def __init__(
        self,
        client: _SearchClientLike,
        *,
        fields: SearchFields,
        semantic_configuration: str,
    ) -> None:
        self._client = client
        self._fields = fields
        self._semantic_configuration = semantic_configuration

    @classmethod
    def from_settings(
        cls, settings: Settings, *, client: _SearchClientLike | None = None
    ) -> "CategoryRoutedSearch":
        if client is None:
            from ..config import build_search_client

            client = build_search_client(settings)
        return cls(
            client,
            fields=settings.search_fields,
            semantic_configuration=settings.search_semantic_config,
        )

    def execute(
        self, query_text: str, config: CategoryConfig
    ) -> tuple[SearchRequestRecord, SearchResultRecord]:
        """Run a query for the given category and return (request_trace, result)."""
        if config.mode == "skip":
            request = SearchRequestRecord(
                mode="skip",
                query_text=query_text,
                top_k=0,
                use_semantic_ranker=False,
            )
            return request, SearchResultRecord(docs=[])

        select = config.select_fields or [
            self._fields.id,
            self._fields.title,
            self._fields.content,
        ]

        kwargs: dict[str, Any] = {
            "search_text": query_text,
            "select": select,
        }

        request = SearchRequestRecord(
            mode=config.mode,
            query_text=query_text,
            top_k=config.top_k,
            use_semantic_ranker=config.use_semantic_ranker,
            facets=list(config.facets),
        )

        if config.mode == "facets_only":
            kwargs["top"] = 0
            kwargs["facets"] = list(config.facets)
        else:
            kwargs["top"] = config.top_k
            if config.facets:
                kwargs["facets"] = list(config.facets)
            if config.use_semantic_ranker:
                kwargs["query_type"] = "semantic"
                kwargs["semantic_configuration_name"] = self._semantic_configuration
                request.semantic_configuration = self._semantic_configuration

        raw = self._client.search(**kwargs)

        docs: list[RetrievedDoc] = []
        facets: dict[str, list[dict[str, Any]]] | None = None

        if config.mode != "facets_only":
            for hit in raw:
                doc_id = hit.get(self._fields.id) or hit.get("id") or ""
                docs.append(
                    RetrievedDoc(
                        id=str(doc_id),
                        title=hit.get(self._fields.title),
                        score=hit.get("@search.score"),
                        snippet=_truncate(hit.get(self._fields.content), 400),
                    )
                )

        get_facets = getattr(raw, "get_facets", None)
        if get_facets is not None:
            try:
                facets = get_facets()
            except Exception:
                facets = None

        return request, SearchResultRecord(docs=docs, facets=facets)


def _truncate(text: Any, n: int) -> str | None:
    if not text:
        return None
    s = str(text)
    return s if len(s) <= n else s[:n] + "..."
