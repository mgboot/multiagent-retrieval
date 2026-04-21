"""Canonical category set + per-category Azure AI Search configuration.

Domain: enterprise / internal-documentation search (engineering wikis, runbooks,
ADRs, HR / security policies, design docs, meeting notes, FAQs, ...).

Each query intent maps to one `Category`. The `CATEGORY_CONFIGS` table tells
the search executor *how* to query Azure AI Search for that intent: top_k,
query type (simple / semantic / facets-only / skip), facets, etc.

The four supported `mode` values are kept on `CategoryConfig` for flexibility
even when no category in this default set uses them (e.g. ``facets_only`` /
``skip``) — downstream users can add categories that do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Category(str, Enum):
    HOW_TO_PROCEDURAL = "how_to_procedural"
    TROUBLESHOOTING_DIAGNOSIS = "troubleshooting_diagnosis"
    POLICY_LOOKUP = "policy_lookup"
    DECISION_HISTORY = "decision_history"
    ARCHITECTURE_EXPLORATION = "architecture_exploration"
    OWNERSHIP_DISCOVERY = "ownership_discovery"
    CHANGE_IMPACT_ANALYSIS = "change_impact_analysis"
    RUNBOOK_EXECUTION = "runbook_execution"
    MEETING_MINUTES_SUMMARIZATION = "meeting_minutes_summarization"
    FAQ_SYNTHESIS = "faq_synthesis"


SearchMode = Literal["semantic", "simple", "facets_only", "skip"]


@dataclass(frozen=True)
class CategoryConfig:
    """How to query Azure AI Search for a given intent.

    Attributes:
        category: The Category enum value.
        description: Short human description, used in the classifier prompt.
        mode: ``semantic`` / ``simple`` (full-text) / ``facets_only`` (no docs,
            just facet aggregations) / ``skip`` (no search, model answers from
            general knowledge).
        top_k: Number of documents to retrieve (ignored for ``facets_only`` /
            ``skip``).
        use_semantic_ranker: Whether to enable Azure AI Search's semantic
            ranker (``query_type='semantic'``).
        facets: List of facet expressions to request.
        select_fields: Which fields to project. ``None`` means default
            (id + title + content).
        answer_prompt_key: Label indicating the per-sub-query answer style for
            this category (currently informational; the answer prompt is shared).
    """

    category: Category
    description: str
    mode: SearchMode
    top_k: int = 20
    use_semantic_ranker: bool = False
    facets: list[str] = field(default_factory=list)
    select_fields: list[str] | None = None
    answer_prompt_key: str = "qa"


# NOTE: top_k / mode values are sensible defaults for an internal-docs index.
# Tune for your actual schema and corpus.
CATEGORY_CONFIGS: dict[Category, CategoryConfig] = {
    Category.HOW_TO_PROCEDURAL: CategoryConfig(
        category=Category.HOW_TO_PROCEDURAL,
        description=(
            "How-to / procedural questions about doing a task "
            "(e.g. 'how do I deploy service X', 'how do I rotate a secret')."
        ),
        mode="semantic",
        top_k=20,
        use_semantic_ranker=True,
        answer_prompt_key="how_to",
    ),
    Category.TROUBLESHOOTING_DIAGNOSIS: CategoryConfig(
        category=Category.TROUBLESHOOTING_DIAGNOSIS,
        description=(
            "Diagnose an error, symptom, or failure mode and surface likely "
            "causes and fixes (e.g. 'service X returns 503 on deploy')."
        ),
        mode="semantic",
        top_k=30,
        use_semantic_ranker=True,
        answer_prompt_key="troubleshooting",
    ),
    Category.POLICY_LOOKUP: CategoryConfig(
        category=Category.POLICY_LOOKUP,
        description=(
            "Look up an internal policy (HR, security, travel, expense, "
            "data-handling, code of conduct, ...)."
        ),
        mode="semantic",
        top_k=10,
        use_semantic_ranker=True,
        answer_prompt_key="policy",
    ),
    Category.DECISION_HISTORY: CategoryConfig(
        category=Category.DECISION_HISTORY,
        description=(
            "Recover the rationale behind a past decision (e.g. ADRs, RFCs, "
            "design-review notes — 'why did we choose AWS over GCP')."
        ),
        mode="semantic",
        top_k=20,
        use_semantic_ranker=True,
        answer_prompt_key="decision_history",
    ),
    Category.ARCHITECTURE_EXPLORATION: CategoryConfig(
        category=Category.ARCHITECTURE_EXPLORATION,
        description=(
            "Explore system architecture: design docs, component diagrams, "
            "data-flow descriptions, integration boundaries."
        ),
        mode="semantic",
        top_k=30,
        use_semantic_ranker=True,
        answer_prompt_key="architecture",
    ),
    Category.OWNERSHIP_DISCOVERY: CategoryConfig(
        category=Category.OWNERSHIP_DISCOVERY,
        description=(
            "Find the owner / on-call / responsible team for a service, "
            "component, or document (CODEOWNERS, service catalog, team pages)."
        ),
        mode="simple",
        top_k=5,
        use_semantic_ranker=False,
        answer_prompt_key="qa",
    ),
    Category.CHANGE_IMPACT_ANALYSIS: CategoryConfig(
        category=Category.CHANGE_IMPACT_ANALYSIS,
        description=(
            "Identify what depends on or is affected by a change "
            "(e.g. 'what breaks if we deprecate the v1 auth API'). "
            "High-recall scan over the corpus."
        ),
        mode="simple",
        top_k=100,
        use_semantic_ranker=False,
        answer_prompt_key="qa",
    ),
    Category.RUNBOOK_EXECUTION: CategoryConfig(
        category=Category.RUNBOOK_EXECUTION,
        description=(
            "Step-by-step remediation guidance from a runbook for a known "
            "incident or operational task (e.g. 'failover database X')."
        ),
        mode="semantic",
        top_k=10,
        use_semantic_ranker=True,
        answer_prompt_key="runbook",
    ),
    Category.MEETING_MINUTES_SUMMARIZATION: CategoryConfig(
        category=Category.MEETING_MINUTES_SUMMARIZATION,
        description=(
            "Retrieve and summarize meeting notes / minutes "
            "(e.g. 'summarize last quarter's architecture-review decisions')."
        ),
        mode="semantic",
        top_k=30,
        use_semantic_ranker=True,
        answer_prompt_key="summarization",
    ),
    Category.FAQ_SYNTHESIS: CategoryConfig(
        category=Category.FAQ_SYNTHESIS,
        description=(
            "Synthesize an answer to a frequently-asked question by gathering "
            "and reconciling content across multiple documents."
        ),
        mode="semantic",
        top_k=50,
        use_semantic_ranker=True,
        answer_prompt_key="faq",
    ),
}


def categories_menu() -> str:
    """Render the category list for the classifier prompt."""
    lines = []
    for cat in Category:
        cfg = CATEGORY_CONFIGS[cat]
        lines.append(f"- {cat.value}: {cfg.description}")
    return "\n".join(lines)
