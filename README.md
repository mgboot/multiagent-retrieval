# multiagent-retrieval

Proof-of-concept agentic retrieval pipeline over Azure AI Search for
**enterprise / internal-documentation search** (engineering wikis, runbooks,
ADRs, HR & security policies, design docs, meeting notes, FAQs, service
catalogs, ...), built on
[Microsoft Agent Framework](https://github.com/microsoft/agent-framework) for Python.

## Why this exists (and how it relates to Azure AI Search Agentic Retrieval)

Azure AI Search now ships a first-party
[**Agentic Retrieval**](https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-overview)
pipeline (Knowledge Base object, currently in **public preview** as of the
2025-11-01-preview API). It uses an LLM to break a complex query into focused
sub-queries, runs them in parallel against your index with semantic reranking,
and returns a unified response plus a query plan.

This repository was built to add agentic-style capabilities to a search
workflow **before** Azure AI Search Agentic Retrieval reaches GA — and to
preserve a few capabilities that the first-party feature does not (yet) offer,
notably **per-intent control over the search request itself** (top_k,
filter shape, semantic on/off, facets-only, or skip-search). Once Agentic
Retrieval is GA and exposes per-intent retrieval profiles, much of this
orchestration becomes redundant — and that's the point: this is a transitional
pattern, not a replacement.

### Side-by-side: this POC vs. Azure AI Search Agentic Retrieval

| Capability | Azure AI Search Agentic Retrieval | This POC |
|---|---|---|
| Status | Public preview (2025-11-01-preview) | Reference POC |
| Hybrid search (text + vector) | ✓ | ✓ (delegated to your existing index) |
| Semantic reranking | ✓ (always on) | ✓ per-category (`use_semantic_ranker`) |
| Compound-query decomposition | ✓ LLM-driven | ✓ LLM-driven (`DecompositionPlan`) |
| Sub-query execution | **Parallel** | **Sequential** — each sub-query sees prior answers as context |
| Chat / conversation history | ✓ Fed into query planning | ✗ Single-turn only (intentional POC scope) |
| Per-intent search **strategy** (semantic / simple / facets-only / skip) | ✗ Single hybrid+semantic strategy | ✓ Driven by `CategoryConfig.mode` |
| Per-intent **top_k** selection | ✗ | ✓ (e.g. `ownership_discovery=5`, `runbook_execution=10`, `change_impact_analysis=100`) |
| Per-intent facets / filter template | ✗ | ✓ Hooks present in `CategoryConfig` |
| Structured filter extraction (OData) | ✗ | Hook present (template-based; not auto-generated yet) |
| Unified-response synthesis across sub-queries | ✓ Built in | ✓ Synthesis agent (skipped when only one sub-query) |
| Query plan / execution trace | ✓ In response payload | ✓ Pydantic `TraceRecord` JSON via `--trace-out` |
| Citations | ✓ Built-in references | ✓ `[doc:<id>]` inline (model-driven) |
| Where the work happens | Inside Azure AI Search | In your app, with Microsoft Agent Framework `Agent`s |

The two **most salient** functional differences are highlighted in bold above:
this POC trades parallel execution for *sequential* sub-queries (so step *N+1*
can depend on step *N*'s results) and exposes *per-intent search-parameter
selection* that Agentic Retrieval does not yet model. In return, it gives up
the built-in chat-history handling that Agentic Retrieval supports out of the
box.

The capability-comparison rows are derived from
`Documents/agentic-retrieval/artifacts/customer-email-capability-comparison.md`
and the [MS Learn Agentic Retrieval overview](https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-overview).

## Architecture

This implements **Architecture 2 — Decomposition Gate + Sequential Classifier
Pipeline** from the architecture options in `Documents/agentic-retrieval`.

### Pipeline

```mermaid
flowchart TB
    UQ([User query]):::io --> DECOMP[Decomposition Agent<br/><i>LLM</i>]:::agent
    DECOMP --> PLAN{compound query?}:::decision
    PLAN -- "no" --> SIMPLE[(Sub-query list<br/>&#91;original query&#93;<br/>synthesis skipped)]:::data
    PLAN -- "yes" --> SPLIT[(Ordered simple sub-queries<br/>&#91;q1, q2, ... qN&#93;<br/>+ synthesis_instructions)]:::data

    subgraph LOOP [Sequential per-sub-query loop]
        direction TB
        ENTER([Take next sub-query in order<br/>+ prior draft answers as context]):::io
        ENTER --> CLS[Classifier Agent<br/><i>LLM &middot; pick 1 of 10 categories</i>]:::agent
        CLS --> CFG[(CategoryConfig<br/>lookup)]:::data
        CFG --> SR[Category-routed Search<br/><i>builds request from CategoryConfig</i>]:::executor
        SR <-- "search request /<br/>hits + facets" --> AIS[(Azure AI Search<br/>pre-existing index)]:::external
        SR --> ANS[Sub-query Answer Agent<br/><i>LLM &middot; cites &#91;doc:id&#93;</i>]:::agent
        ANS --> ACC[/Append draft answer<br/>to context/]:::io
        ACC --> MORE{more sub-queries?}:::decision
        MORE -- "yes" --> ENTER
        MORE -- "no" --> DRAFTS[(Ordered draft answers)]:::data
    end

    SIMPLE --> ENTER
    SPLIT --> ENTER
    DRAFTS -- "single-query plan" --> FINAL1[Use the only draft answer<br/>as the final answer]:::executor
    DRAFTS -- "compound plan" --> SYN[Synthesis Agent<br/><i>LLM &middot; merges per-sub-query answers</i>]:::agent
    FINAL1 --> FA([Final answer<br/>+ TraceRecord JSON]):::io
    SYN --> FA

    classDef agent fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    classDef executor fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef data fill:#f3e5f5,stroke:#6a1b9a,color:#4a148c
    classDef external fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef io fill:#fafafa,stroke:#616161,color:#212121
    classDef decision fill:#fffde7,stroke:#f9a825,color:#f57f17
```

Key properties of this graph:

- **The decomposition step emits the whole execution plan**. A simple query
  becomes a one-item ordered list containing the original query; a compound
  query becomes an ordered list of simple sub-queries plus
  `synthesis_instructions`.
- **Every sub-query goes through the same path** —
  classifier -> `CategoryConfig` lookup -> category-routed Search -> draft
  answer. Compound queries do not get a special retrieval path; they just
  produce more than one ordered sub-query.
- **Sub-queries run sequentially**, in the order the decomposer specifies. Each
  one sees a context block containing every prior sub-query and its draft
  answer, so step *N+1* can build on step *N*.
- **Single-intent plans skip synthesis** (the per-sub-query answer *is* the
  final answer). Compound plans get a synthesis pass that follows the
  `synthesis_instructions` from the decomposition step.

### Category routing — how the Classifier shapes the Search request

```mermaid
flowchart LR
    CLS[Classifier output<br/>category = X]:::agent --> CFG[(CategoryConfig&#91;X&#93;)]:::data

    CFG --> M[mode<br/><i>semantic / simple /<br/>facets_only / skip</i>]:::param
    CFG --> K[top_k<br/><i>5 to 100</i>]:::param
    CFG --> SR[use_semantic_ranker<br/><i>+ semantic_configuration</i>]:::param
    CFG --> FS[facets /<br/>select_fields]:::param

    M --> REQ[Azure AI Search request]:::executor
    K --> REQ
    SR --> REQ
    FS --> REQ
    REQ --> AIS[(Azure AI Search)]:::external

    classDef agent fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    classDef executor fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef data fill:#f3e5f5,stroke:#6a1b9a,color:#4a148c
    classDef external fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef param fill:#fafafa,stroke:#616161,color:#212121
```

This is where the IP lives. The classifier's only job is to pick a category;
the *category itself* carries the search policy as data (`CategoryConfig`).
That's what lets `ownership_discovery` issue a focused 5-doc keyword lookup
while `change_impact_analysis` issues a 100-doc high-recall scan and
`runbook_execution` issues a semantic-reranked 10-doc fetch — all with no
branching code in the orchestrator. To add or retune an intent, you edit one
row in `CATEGORY_CONFIGS`.

> Both diagrams are also available as standalone files at
> [`docs/architecture.mmd`](docs/architecture.mmd) and
> [`docs/category-routing.mmd`](docs/category-routing.mmd) for export to
> PNG / SVG via [mermaid-cli](https://github.com/mermaid-js/mermaid-cli).

## Why orchestrator + Agents (not a single open-ended agent)

This POC deliberately does **not** use an MCP-backed open-ended agent loop
(Architecture 3/4 in the source design doc). The four LLM steps are
[`agent_framework.Agent`][agent] instances — that's where the framework's value
shows up — but the control flow between them is plain async Python. This keeps
the pipeline deterministic, easy to debug, and produces a clean structured
trace (see below) that's the substrate for evaluation.

[agent]: https://github.com/microsoft/agent-framework/tree/main/python/samples/02-agents

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev]
copy .env.example .env
# edit .env to point at your Foundry project + Azure AI Search index
az login
```

Required environment variables:

| Variable | Purpose |
|---|---|
| `FOUNDRY_PROJECT_ENDPOINT` | Azure AI Foundry project endpoint |
| `FOUNDRY_MODEL` | Default chat model deployment name |
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search service URL |
| `AZURE_SEARCH_INDEX` | Pre-existing index to query |
| `AZURE_SEARCH_API_KEY` | Optional; if unset, `AzureCliCredential` is used |
| `AZURE_SEARCH_SEMANTIC_CONFIG` | Semantic configuration name (default `default`) |

Optional per-stage model overrides: `DECOMPOSITION_MODEL`, `CLASSIFIER_MODEL`,
`ANSWER_MODEL`, `SYNTHESIS_MODEL`. Each falls back to `FOUNDRY_MODEL`.

Field name overrides if your index schema differs from the defaults
(`id`, `title`, `content`, `category`): `SEARCH_FIELD_*`.

## Usage

```powershell
multiagent-retrieval ask "How do I rotate a database secret?"

multiagent-retrieval ask `
  "How do I deploy the payments service, who owns it, and what breaks if its v1 API is deprecated?" `
  --trace-out trace.json
```

The CLI prints the final answer plus a one-line-per-sub-query summary, and (with
`--trace-out`) writes the full structured trace as JSON.

### Trace JSON shape

```jsonc
{
  "query": "...",
  "decomposition": {
    "is_compound": true,
    "sub_queries": ["...", "..."],
    "synthesis_instructions": "..."
  },
  "sub_queries": [
    {
      "text": "...",
      "category": "how_to_procedural",
      "classifier_rationale": "...",
      "search_request": { "mode": "semantic", "top_k": 20, "...": "..." },
      "search_result": { "docs": [{ "id": "...", "score": 0.87, "snippet": "..." }] },
      "draft_answer": "...",
      "elapsed_ms": { "classify": 320, "search": 180, "answer": 1200 }
    }
  ],
  "final_answer": "...",
  "elapsed_ms": { "decomposition": 320, "synthesis": 610, "total": 4500 }
}
```

## Categories

10 categories live in `src/multiagent_retrieval/categories.py`. Each maps to a
`CategoryConfig` that drives the Azure AI Search request:

| Category | Mode | top_k | Semantic ranker | Example |
|---|---|---:|:---:|---|
| `how_to_procedural` | semantic | 20 | ✓ | "how do I deploy service X" |
| `troubleshooting_diagnosis` | semantic | 30 | ✓ | "service X returns 503 on deploy" |
| `policy_lookup` | semantic | 10 | ✓ | "what's the laptop-loss reporting policy" |
| `decision_history` | semantic | 20 | ✓ | "why did we choose AWS over GCP" |
| `architecture_exploration` | semantic | 30 | ✓ | "how does the payments data flow work" |
| `ownership_discovery` | simple | 5 | | "who owns the payments service" |
| `change_impact_analysis` | simple | 100 | | "what breaks if we deprecate v1 auth" |
| `runbook_execution` | semantic | 10 | ✓ | "failover database X" |
| `meeting_minutes_summarization` | semantic | 30 | ✓ | "summarize last quarter's arch-review decisions" |
| `faq_synthesis` | semantic | 50 | ✓ | "what's our stance on monorepos" |

Edit `CATEGORY_CONFIGS` to tune `top_k`, facets, semantic config, etc. The
machinery also supports `facets_only` (no docs, just aggregations) and `skip`
(no search, model answers from general knowledge); no default category uses
those modes, but you can add categories that do.

## Layout

```
src/multiagent_retrieval/
├── cli.py                # Typer CLI
├── config.py             # env loading, FoundryChatClient + SearchClient factories
├── categories.py         # Category enum + CATEGORY_CONFIGS
├── models.py             # Pydantic message + trace shapes
├── prompts/              # $var-substituted .md templates
│   ├── decomposition.md
│   ├── classifier.md
│   ├── per_subquery_answer.md
│   └── synthesis.md
├── search/client.py      # Per-CategoryConfig Azure AI Search wrapper
└── workflow/
    ├── agents.py         # Four agent factories
    └── pipeline.py       # Pipeline.run(query) -> TraceRecord
tests/                    # Mocked-LLM + mocked-Search smoke + unit tests
```

## Out of scope (POC)

- Multi-turn conversation history (all queries are single-turn).
- Per-category model overrides at the call level (the hook exists in
  `CategoryConfig`/`Settings` but isn't wired into the answer agent).
- An evaluation harness — but the trace JSON is shaped for one.
