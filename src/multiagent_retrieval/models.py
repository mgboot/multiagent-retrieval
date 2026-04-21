"""Pydantic models for pipeline messages and the JSON trace shape."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .categories import Category


class DecompositionPlan(BaseModel):
    """Output of the decomposition agent."""

    is_compound: bool
    sub_queries: list[str] = Field(default_factory=list)
    synthesis_instructions: str = ""

    def normalized(self, original_query: str) -> "DecompositionPlan":
        """Ensure invariants: at least one sub-query (the original if simple)."""
        if not self.sub_queries:
            return DecompositionPlan(
                is_compound=False,
                sub_queries=[original_query],
                synthesis_instructions=self.synthesis_instructions,
            )
        return self


class ClassifierDecision(BaseModel):
    """Output of the classifier agent."""

    category: Category
    rationale: str = ""


class RetrievedDoc(BaseModel):
    id: str
    title: str | None = None
    score: float | None = None
    snippet: str | None = None


class SearchRequestRecord(BaseModel):
    """What the search executor actually sent to Azure AI Search.

    Captured for the trace; not sent to the model.
    """

    mode: str
    query_text: str
    top_k: int
    use_semantic_ranker: bool
    facets: list[str] = Field(default_factory=list)
    semantic_configuration: str | None = None


class SearchResultRecord(BaseModel):
    docs: list[RetrievedDoc] = Field(default_factory=list)
    facets: dict[str, list[dict[str, Any]]] | None = None


class SubQueryTrace(BaseModel):
    text: str
    category: Category
    classifier_rationale: str = ""
    search_request: SearchRequestRecord | None = None
    search_result: SearchResultRecord | None = None
    draft_answer: str = ""
    elapsed_ms: dict[str, int] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    """Full structured trace of one pipeline invocation."""

    query: str
    decomposition: DecompositionPlan
    sub_queries: list[SubQueryTrace] = Field(default_factory=list)
    final_answer: str = ""
    elapsed_ms: dict[str, int] = Field(default_factory=dict)
