"""Environment configuration and client factories.

All Azure clients are constructed here so the rest of the codebase can stay
test-friendly. Tests should construct a `Settings` instance directly and pass
mocked clients into `Pipeline`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from azure.core.credentials import AzureKeyCredential
from azure.identity import AzureCliCredential
from azure.search.documents import SearchClient
from dotenv import load_dotenv


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Required environment variable {name!r} is not set. "
            "See .env.example."
        )
    return value


def _optional(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class SearchFields:
    """Names of the fields the pipeline reads/filters/selects on."""

    id: str = "id"
    title: str = "title"
    content: str = "content"
    category: str = "category"

    @classmethod
    def from_env(cls) -> "SearchFields":
        return cls(
            id=_optional("SEARCH_FIELD_ID", "id"),
            title=_optional("SEARCH_FIELD_TITLE", "title"),
            content=_optional("SEARCH_FIELD_CONTENT", "content"),
            category=_optional("SEARCH_FIELD_CATEGORY", "category"),
        )


@dataclass(frozen=True)
class Settings:
    foundry_endpoint: str
    default_model: str
    decomposition_model: str
    classifier_model: str
    answer_model: str
    synthesis_model: str

    search_endpoint: str
    search_index: str
    search_api_key: str | None
    search_semantic_config: str
    search_fields: SearchFields = field(default_factory=SearchFields)

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        if load_dotenv_file:
            load_dotenv()

        default_model = _required("FOUNDRY_MODEL")
        return cls(
            foundry_endpoint=_required("FOUNDRY_PROJECT_ENDPOINT"),
            default_model=default_model,
            decomposition_model=_optional("DECOMPOSITION_MODEL", default_model),
            classifier_model=_optional("CLASSIFIER_MODEL", default_model),
            answer_model=_optional("ANSWER_MODEL", default_model),
            synthesis_model=_optional("SYNTHESIS_MODEL", default_model),
            search_endpoint=_required("AZURE_SEARCH_ENDPOINT"),
            search_index=_required("AZURE_SEARCH_INDEX"),
            search_api_key=os.environ.get("AZURE_SEARCH_API_KEY") or None,
            search_semantic_config=_optional(
                "AZURE_SEARCH_SEMANTIC_CONFIG", "default"
            ),
            search_fields=SearchFields.from_env(),
        )


@lru_cache(maxsize=1)
def _shared_credential() -> AzureCliCredential:
    return AzureCliCredential()


def build_search_client(settings: Settings) -> SearchClient:
    """Create a SearchClient using key auth if provided, otherwise AzureCliCredential."""
    if settings.search_api_key:
        cred = AzureKeyCredential(settings.search_api_key)
    else:
        cred = _shared_credential()
    return SearchClient(
        endpoint=settings.search_endpoint,
        index_name=settings.search_index,
        credential=cred,
    )


def build_foundry_chat_client(settings: Settings, *, model: str | None = None):
    """Create a `FoundryChatClient` for a given model deployment.

    Imported lazily so tests that mock the pipeline don't need the SDK installed.
    """
    from agent_framework.foundry import FoundryChatClient  # type: ignore

    return FoundryChatClient(
        project_endpoint=settings.foundry_endpoint,
        model=model or settings.default_model,
        credential=_shared_credential(),
    )
