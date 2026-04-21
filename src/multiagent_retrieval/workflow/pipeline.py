"""End-to-end pipeline orchestrator.

Implements Architecture 2 from the agentic-retrieval advisory:
    decomposition -> per-sub-query (classify -> category-routed search ->
    sub-answer) -> synthesis

The orchestrator is plain async Python because sub-queries must run
sequentially (each may depend on the previous one) and the control flow is
deterministic. The four LLM steps themselves are Microsoft Agent Framework
`Agent` instances, so the framework is the unit of LLM execution while
orchestration stays explicit and traceable.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from .agents import (
    build_answer_agent,
    build_classifier_agent,
    build_decomposition_agent,
    build_synthesis_agent,
)
from ..categories import CATEGORY_CONFIGS, Category, categories_menu
from ..models import (
    ClassifierDecision,
    DecompositionPlan,
    SearchRequestRecord,
    SearchResultRecord,
    SubQueryTrace,
    TraceRecord,
)
from ..prompts import render
from ..search.client import CategoryRoutedSearch

logger = logging.getLogger(__name__)


class _AgentLike(Protocol):
    async def run(self, message: str, /) -> Any: ...


@dataclass
class Pipeline:
    """Sequential decomposition + classifier + search pipeline.

    Construct via :meth:`from_settings` for the production wiring, or pass
    pre-built agents and a search executor directly for tests.
    """

    decomposition_agent: _AgentLike
    classifier_agent: _AgentLike
    answer_agent: _AgentLike
    synthesis_agent: _AgentLike
    search: CategoryRoutedSearch

    # ------------------------------------------------------------------ ctor
    @classmethod
    def from_settings(cls, settings: Any | None = None) -> "Pipeline":
        from ..config import (
            Settings,
            build_foundry_chat_client,
        )

        settings = settings or Settings.from_env()
        return cls(
            decomposition_agent=build_decomposition_agent(
                build_foundry_chat_client(settings, model=settings.decomposition_model)
            ),
            classifier_agent=build_classifier_agent(
                build_foundry_chat_client(settings, model=settings.classifier_model)
            ),
            answer_agent=build_answer_agent(
                build_foundry_chat_client(settings, model=settings.answer_model)
            ),
            synthesis_agent=build_synthesis_agent(
                build_foundry_chat_client(settings, model=settings.synthesis_model)
            ),
            search=CategoryRoutedSearch.from_settings(settings),
        )

    # ------------------------------------------------------------------ run
    async def run(self, query: str) -> TraceRecord:
        t0 = _now_ms()

        # 1. Decomposition
        decomp_t0 = _now_ms()
        plan = await self._decompose(query)
        plan = plan.normalized(query)
        decomp_ms = _now_ms() - decomp_t0

        sub_traces: list[SubQueryTrace] = []
        prior_answers: list[tuple[str, str]] = []  # (sub_query, draft_answer)

        # 2. Sequential per-sub-query loop
        for idx, sub in enumerate(plan.sub_queries):
            sq_trace = await self._run_sub_query(sub, prior_answers)
            sub_traces.append(sq_trace)
            prior_answers.append((sub, sq_trace.draft_answer))

        # 3. Synthesis
        synth_t0 = _now_ms()
        if len(plan.sub_queries) == 1:
            # Simple query: the per-sub-query draft IS the final answer.
            final_answer = sub_traces[0].draft_answer
        else:
            final_answer = await self._synthesize(query, plan, sub_traces)
        synth_ms = _now_ms() - synth_t0

        return TraceRecord(
            query=query,
            decomposition=plan,
            sub_queries=sub_traces,
            final_answer=final_answer,
            elapsed_ms={
                "decomposition": decomp_ms,
                "synthesis": synth_ms,
                "total": _now_ms() - t0,
            },
        )

    # ----------------------------------------------------------- per-step

    async def _decompose(self, query: str) -> DecompositionPlan:
        prompt = render("decomposition", query=query)
        text = await _agent_text(self.decomposition_agent, prompt)
        try:
            data = _parse_json(text)
            return DecompositionPlan.model_validate(data)
        except Exception:
            logger.warning(
                "Decomposition agent returned non-parseable output; "
                "falling back to single-intent treatment. Raw: %r",
                text[:300],
            )
            return DecompositionPlan(
                is_compound=False, sub_queries=[query], synthesis_instructions=""
            )

    async def _classify(self, sub_query: str) -> ClassifierDecision:
        prompt = render(
            "classifier", categories=categories_menu(), sub_query=sub_query
        )
        text = await _agent_text(self.classifier_agent, prompt)
        try:
            data = _parse_json(text)
            return ClassifierDecision.model_validate(data)
        except Exception:
            logger.warning(
                "Classifier agent returned non-parseable output; defaulting "
                "to specific_lookup. Raw: %r",
                text[:300],
            )
            return ClassifierDecision(
                category=Category.SPECIFIC_LOOKUP,
                rationale="fallback: classifier output was unparseable",
            )

    async def _run_sub_query(
        self, sub_query: str, prior_answers: list[tuple[str, str]]
    ) -> SubQueryTrace:
        timings: dict[str, int] = {}

        # Classify
        t = _now_ms()
        decision = await self._classify(sub_query)
        timings["classify"] = _now_ms() - t
        config = CATEGORY_CONFIGS[decision.category]

        # Search
        t = _now_ms()
        request: SearchRequestRecord
        result: SearchResultRecord
        try:
            request, result = self.search.execute(sub_query, config)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Search failed for sub-query %r: %s", sub_query, exc)
            request = SearchRequestRecord(
                mode=config.mode,
                query_text=sub_query,
                top_k=config.top_k,
                use_semantic_ranker=config.use_semantic_ranker,
            )
            result = SearchResultRecord(docs=[])
        timings["search"] = _now_ms() - t

        # Per-sub-query answer
        t = _now_ms()
        draft_answer = await self._draft_answer(
            sub_query, decision.category, result, prior_answers
        )
        timings["answer"] = _now_ms() - t

        return SubQueryTrace(
            text=sub_query,
            category=decision.category,
            classifier_rationale=decision.rationale,
            search_request=request,
            search_result=result,
            draft_answer=draft_answer,
            elapsed_ms=timings,
        )

    async def _draft_answer(
        self,
        sub_query: str,
        category: Category,
        result: SearchResultRecord,
        prior_answers: list[tuple[str, str]],
    ) -> str:
        config = CATEGORY_CONFIGS[category]

        if prior_answers:
            prior_block = "Prior sub-query answers (for context):\n" + "\n".join(
                f"  Q: {q}\n  A: {a}" for q, a in prior_answers
            )
        else:
            prior_block = "(no prior sub-query context)"

        if config.mode == "facets_only":
            facet_note = " — facets only"
            evidence = json.dumps(result.facets or {}, indent=2)
        elif config.mode == "skip":
            facet_note = " — no retrieval (general knowledge)"
            evidence = "(none)"
        else:
            facet_note = ""
            if not result.docs:
                evidence = "(no documents retrieved)"
            else:
                evidence = "\n\n".join(
                    f"[doc:{d.id}] title={d.title or ''}\n{d.snippet or ''}"
                    for d in result.docs
                )

        prompt = render(
            "per_subquery_answer",
            category=category.value,
            category_guidance=config.description,
            sub_query=sub_query,
            prior_context_block=prior_block,
            num_docs=str(len(result.docs)),
            facet_note=facet_note,
            evidence=evidence,
        )
        return await _agent_text(self.answer_agent, prompt)

    async def _synthesize(
        self,
        original_query: str,
        plan: DecompositionPlan,
        sub_traces: list[SubQueryTrace],
    ) -> str:
        sub_block = "\n\n".join(
            f"  [{i + 1}] Sub-query: {st.text}\n      Category: {st.category.value}\n"
            f"      Answer: {st.draft_answer}"
            for i, st in enumerate(sub_traces)
        )
        prompt = render(
            "synthesis",
            original_query=original_query,
            sub_query_block=sub_block,
            synthesis_instructions=plan.synthesis_instructions or "(none provided)",
        )
        return await _agent_text(self.synthesis_agent, prompt)


# --------------------------------------------------------------------- helpers


def _now_ms() -> int:
    return int(time.perf_counter() * 1000)


async def _agent_text(agent: _AgentLike, message: str) -> str:
    """Call an Agent and return the response as plain text.

    Tolerates either an `AgentResponse` (real SDK) or a plain string (fakes).
    """
    response = await agent.run(message)
    if isinstance(response, str):
        return response
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text
    # Fall back to messages[0].text if available.
    messages = getattr(response, "messages", None)
    if messages:
        first = messages[0]
        first_text = getattr(first, "text", None)
        if isinstance(first_text, str):
            return first_text
    return str(response)


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def _parse_json(text: str) -> Any:
    """Parse JSON, tolerating ```json fences or surrounding prose."""
    cleaned = _JSON_FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Last-ditch: extract the first {...} block.
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError(f"No JSON object found in agent output: {text!r}")
