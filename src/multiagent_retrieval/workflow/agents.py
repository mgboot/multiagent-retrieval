"""Factory functions for the four pipeline agents.

Each agent is a Microsoft Agent Framework `Agent` whose system instructions are
loaded from `prompts/`. We deliberately keep the agents *single-shot* — no
tools, no multi-turn loops — so the surrounding orchestrator stays in full
control of decomposition, routing, and synthesis. This is the key property
that makes Architecture 2 deterministic and traceable.
"""

from __future__ import annotations

from typing import Any, Protocol


class _ChatClientLike(Protocol):
    """Minimal protocol so tests can inject fakes without importing the SDK."""

    ...  # Agent's __init__ only needs a client object that the framework recognizes.


def _build_agent(client: Any, *, name: str, instructions: str):
    """Construct an `agent_framework.Agent` lazily.

    Imported lazily so that tests using fake agents don't need the SDK at all.
    """
    from agent_framework import Agent  # type: ignore

    return Agent(client=client, name=name, instructions=instructions)


# Each factory returns an Agent configured with a static system prompt.
# The orchestrator passes the per-call user message at run time.

DECOMPOSITION_INSTRUCTIONS = (
    "You decompose user queries into ordered sub-queries when they contain "
    "multiple intents. You always reply with strict JSON matching the schema "
    "the user shows you. You never include prose outside the JSON."
)

CLASSIFIER_INSTRUCTIONS = (
    "You classify a single sub-query into exactly one category from a fixed "
    "list provided in the user message. You always reply with strict JSON of "
    "the form {\"category\": \"...\", \"rationale\": \"...\"}."
)

ANSWER_INSTRUCTIONS = (
    "You answer one focused sub-query using the retrieved evidence the user "
    "provides. You cite documents inline as [doc:<id>]. You never invent "
    "facts that are not in the evidence."
)

SYNTHESIS_INSTRUCTIONS = (
    "You combine answers to ordered sub-queries into a single coherent "
    "response to the user's original query. You preserve [doc:<id>] citations "
    "and do not introduce new facts."
)


def build_decomposition_agent(client: Any):
    return _build_agent(
        client, name="decomposer", instructions=DECOMPOSITION_INSTRUCTIONS
    )


def build_classifier_agent(client: Any):
    return _build_agent(
        client, name="classifier", instructions=CLASSIFIER_INSTRUCTIONS
    )


def build_answer_agent(client: Any):
    return _build_agent(
        client, name="sub_query_answerer", instructions=ANSWER_INSTRUCTIONS
    )


def build_synthesis_agent(client: Any):
    return _build_agent(
        client, name="synthesizer", instructions=SYNTHESIS_INSTRUCTIONS
    )
