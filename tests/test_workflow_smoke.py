import json

import pytest

from multiagent_retrieval.categories import Category
from multiagent_retrieval.config import SearchFields
from multiagent_retrieval.models import DecompositionPlan
from multiagent_retrieval.search.client import CategoryRoutedSearch
from multiagent_retrieval.workflow.pipeline import Pipeline, _parse_json


# ---------------------------------------------------------- JSON parsing


def test_parse_json_handles_fenced_output():
    text = '```json\n{"category": "policy_lookup", "rationale": "x"}\n```'
    assert _parse_json(text) == {"category": "policy_lookup", "rationale": "x"}


def test_parse_json_extracts_object_from_prose():
    text = (
        'Sure! Here is the answer:\n'
        '{"is_compound": false, "sub_queries": ["q"], "synthesis_instructions": ""}\n'
        'Let me know.'
    )
    parsed = _parse_json(text)
    assert parsed["is_compound"] is False
    assert parsed["sub_queries"] == ["q"]


# ---------------------------------------------------------- Decomposition normalization


def test_decomposition_plan_normalized_fills_missing_subquery():
    plan = DecompositionPlan(is_compound=False, sub_queries=[]).normalized("hello")
    assert plan.sub_queries == ["hello"]


# ---------------------------------------------------------- End-to-end smoke


class FakeAgent:
    """Minimal stand-in for `agent_framework.Agent`."""

    def __init__(self, responses):
        self._responses = list(responses)

    async def run(self, message):  # noqa: ARG002
        if not self._responses:
            raise AssertionError("FakeAgent ran out of canned responses")
        return self._responses.pop(0)


class FakeSearchHit(dict):
    pass


class FakeSearchPaged(list):
    """Mimic SearchItemPaged enough for our wrapper."""

    def __init__(self, hits, facets=None):
        super().__init__(hits)
        self._facets = facets

    def get_facets(self):
        return self._facets


class FakeSearchClient:
    def __init__(self, hits_by_query=None, facets=None):
        self._hits_by_query = hits_by_query or {}
        self._facets = facets
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        text = kwargs.get("search_text", "")
        hits = self._hits_by_query.get(text, [])
        return FakeSearchPaged(hits, facets=self._facets)


def _build_pipeline(decomp_resp, classifier_resps, answer_resps, synth_resp,
                    search_client):
    search = CategoryRoutedSearch(
        search_client,
        fields=SearchFields(),
        semantic_configuration="default",
    )
    return Pipeline(
        decomposition_agent=FakeAgent([decomp_resp]),
        classifier_agent=FakeAgent(classifier_resps),
        answer_agent=FakeAgent(answer_resps),
        synthesis_agent=FakeAgent([synth_resp]),
        search=search,
    )


@pytest.mark.asyncio
async def test_simple_query_skips_synthesis():
    decomp = json.dumps(
        {
            "is_compound": False,
            "sub_queries": ["who owns the payments service?"],
            "synthesis_instructions": "",
        }
    )
    classifier = json.dumps(
        {"category": Category.OWNERSHIP_DISCOVERY.value, "rationale": "owner lookup"}
    )
    answer = "The payments service is owned by Team Cashflow [doc:catalog-payments]."

    hits = {
        "who owns the payments service?": [
            FakeSearchHit(
                id="catalog-payments",
                title="Service catalog: payments",
                content="Owner: Team Cashflow. On-call: payments-oncall.",
            ),
        ]
    }
    pipeline = _build_pipeline(
        decomp, [classifier], [answer], "SHOULD_NOT_BE_USED",
        FakeSearchClient(hits_by_query=hits),
    )

    trace = await pipeline.run("who owns the payments service?")

    assert trace.decomposition.is_compound is False
    assert len(trace.sub_queries) == 1
    assert trace.sub_queries[0].category is Category.OWNERSHIP_DISCOVERY
    # Ownership discovery uses a focused simple search.
    assert trace.sub_queries[0].search_request.mode == "simple"
    assert trace.sub_queries[0].search_request.top_k == 5
    assert trace.sub_queries[0].search_result.docs[0].id == "catalog-payments"
    assert trace.final_answer == answer  # synthesis not invoked


@pytest.mark.asyncio
async def test_compound_query_runs_sequentially_and_synthesizes():
    decomp = json.dumps(
        {
            "is_compound": True,
            "sub_queries": [
                "how do I deploy the payments service?",
                "who owns the payments service?",
            ],
            "synthesis_instructions": (
                "First give the deploy steps, then state who to ping if something breaks."
            ),
        }
    )
    classifier_a = json.dumps(
        {"category": Category.HOW_TO_PROCEDURAL.value, "rationale": "how-to"}
    )
    classifier_b = json.dumps(
        {"category": Category.OWNERSHIP_DISCOVERY.value, "rationale": "owner"}
    )
    answer_a = "Deploy with `make deploy payments` [doc:runbook-payments]."
    answer_b = "Owned by Team Cashflow [doc:catalog-payments]."
    final = (
        "Deploy with `make deploy payments`. If anything breaks, ping Team Cashflow."
    )

    hits = {
        "how do I deploy the payments service?": [
            FakeSearchHit(
                id="runbook-payments",
                title="Payments deploy runbook",
                content="Run `make deploy payments` from main.",
            ),
        ],
        "who owns the payments service?": [
            FakeSearchHit(
                id="catalog-payments",
                title="Service catalog: payments",
                content="Owner: Team Cashflow.",
            ),
        ],
    }

    pipeline = _build_pipeline(
        decomp,
        [classifier_a, classifier_b],
        [answer_a, answer_b],
        final,
        FakeSearchClient(hits_by_query=hits),
    )

    trace = await pipeline.run(
        "how do I deploy the payments service and who owns it?"
    )

    assert trace.decomposition.is_compound is True
    assert [s.text for s in trace.sub_queries] == [
        "how do I deploy the payments service?",
        "who owns the payments service?",
    ]
    assert trace.sub_queries[0].category is Category.HOW_TO_PROCEDURAL
    assert trace.sub_queries[1].category is Category.OWNERSHIP_DISCOVERY
    # how_to uses semantic ranker; ownership uses plain simple search.
    assert trace.sub_queries[0].search_request.use_semantic_ranker is True
    assert trace.sub_queries[1].search_request.use_semantic_ranker is False
    assert trace.final_answer == final


@pytest.mark.asyncio
async def test_change_impact_uses_high_recall_request_shape():
    """change_impact_analysis must hit Search with simple-mode + a high top_k."""
    decomp = json.dumps(
        {
            "is_compound": False,
            "sub_queries": ["what breaks if we deprecate the v1 auth API?"],
            "synthesis_instructions": "",
        }
    )
    classifier = json.dumps(
        {"category": Category.CHANGE_IMPACT_ANALYSIS.value, "rationale": "impact"}
    )
    answer = "Affected: gateway, mobile-app [doc:gw-1][doc:mob-2]."

    hits = {
        "what breaks if we deprecate the v1 auth API?": [
            FakeSearchHit(id="gw-1", title="Gateway", content="uses v1 auth"),
            FakeSearchHit(id="mob-2", title="Mobile app", content="uses v1 auth"),
        ]
    }
    fake_client = FakeSearchClient(hits_by_query=hits)
    pipeline = _build_pipeline(
        decomp, [classifier], [answer], "X", fake_client,
    )

    trace = await pipeline.run("what breaks if we deprecate the v1 auth API?")

    sub = trace.sub_queries[0]
    assert sub.category is Category.CHANGE_IMPACT_ANALYSIS
    assert sub.search_request.mode == "simple"
    assert sub.search_request.top_k == 100
    # The Azure SDK call should not request semantic ranker.
    assert "query_type" not in fake_client.calls[0]
    assert fake_client.calls[0]["top"] == 100


@pytest.mark.asyncio
async def test_unparseable_decomposition_falls_back_to_simple():
    decomp = "not json at all, just prose"
    classifier = json.dumps(
        {"category": Category.HOW_TO_PROCEDURAL.value, "rationale": "x"}
    )
    answer = "ok"
    pipeline = _build_pipeline(
        decomp, [classifier], [answer], "X",
        FakeSearchClient(hits_by_query={"hello": []}),
    )

    trace = await pipeline.run("hello")

    assert trace.decomposition.is_compound is False
    assert trace.decomposition.sub_queries == ["hello"]
