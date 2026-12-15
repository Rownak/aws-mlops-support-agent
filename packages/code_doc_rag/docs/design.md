# `code_doc_rag` — Design (Two-Day MVP)

Status: Draft · Owner: Utep BD · Last updated: 2026-12-13

## 1. Summary

`code_doc_rag` is a grounded coding assistant built on `rag_core`. It answers two kinds of requests:

- **Discover**: find relevant code and/or documentation and return ranked results with source IDs and short summaries.
- **Generate**: retrieve code and documentation as context, then generate code that cites the evidence it used.

The MVP tests two design bets, each against a baseline:

1. **Description-based code retrieval** (embed LLM-generated descriptions of code, match queries against them) vs. **raw-code embeddings**.
2. **Closed-plan routing** (one structured-output planner call, then a fixed graph) vs. **a tool-calling agent** using the same tools.

The results are reported whichever way they go.

## 2. Scope

### MVP (in scope)

| Capability | Notes |
|---|---|
| Code retrieval over CosQA | Description index (`code-desc`) plus raw-code baseline (`code-raw`) |
| Documentation retrieval over FreshStack LangChain | Uses FreshStack's provided chunks, unchanged |
| Planner (closed plan) | One structured-output call returning mode and sources |

| Fixed execution graph | Plan → parallel retrieval → sufficiency gate → respond |
| Discover mode | Ranked results; IDs and links from metadata, summaries from the LLM |
| Generate mode | Code with `[S#]` citations, plus a validator |
| Tool-calling agent baseline | Same tools; used only for the routing comparison |
| Evaluation harness | Routing, retrieval, generation and abstention; one command each |
| CLI | `discover`, `generate`, `ask` (planner-routed), `eval` |

### Non-goals (MVP)

- MCP server or adapter
- Hybrid BM25 + dense retrieval, query rewriting, multi-hop retrieval
- AST chunking (corpus items are already function-level or pre-chunked)
- AWS-domain code corpus; botocore API-hallucination check
- Executing generated code
- LLM-as-judge scoring
- Deployment (ECS), Streamlit UI, Jira escalation
- Leaderboard-comparable numbers (pools are reduced; see §5.2 and §11)

## 3. Architecture

```
user query
   │
   ▼
┌──────────┐   Plan{mode, sources, queries}
│ Planner  │──────────────────────────────┐
└──────────┘                              ▼
                          ┌──────────── fan-out ────────────┐
                          ▼                                 ▼
                   search_code (active code corpus) search_docs (docs)
                          └──────────── fan-in ─────────────┘
                                         ▼
                              Evidence assembly (IDs S1..Sn,
                              per-source budgets, dedupe)
                                         ▼
                              Sufficiency gate (per source)
                          ┌──────────────┼──────────────────┐
                          ▼              ▼                  ▼
                     Discover       Generate +          Abstain /
                     response       validator           clarify
```

- Implemented as a LangGraph `StateGraph` with fixed edges. The LLM fills in the plan; it never chooses the control flow.
- Each queried namespace embeds the search query separately (at most two embedding calls per request). Sharing one query vector is a possible optimization, not an MVP requirement.
- The agent baseline (`agent_baseline.py`) is a separate graph using the same tool functions. It is not part of the production path.

## 4. Package boundaries

**Rule:** anything the support agent could use by changing YAML belongs in `rag_core`. Anything specific to coding-assistant behavior belongs in `code_doc_rag`.

### 4.1 `rag_core` — features required

All additions are optional-argument or new-function changes. With defaults, the support agent's behavior is unchanged.

**Required additions**

| Feature | Purpose | Location |
|---|---|---|
| **Namespace on the store**: `PineconeStore.get_store(namespace=None)` | One index, one namespace per corpus. When `None`, the store is built exactly as today | `vectorstores/pinecone_store.py` |
| **Configurable ID key**: `PineconeRetriever(id_key="chunk_id")` | Map `SearchResult.doc_id` to corpus IDs (CosQA, FreshStack) | `retriever/pinecone.py` |
| **Paired bootstrap CI** and per-query metric scores (`PerQueryResult.scores`, default empty) | Compare two retrievers on the same queries (`code-desc` vs `code-raw`) | `evals/metrics.py`, `evals/ir_runner.py` |

**Optional addition (no existing caller in rag_core; `code_doc_rag` calls it at startup)**

| Feature | Purpose | Location |
|---|---|---|
| **Index compatibility check**: `PineconeStore.check_compatible(embedding_model, metric)`, built on `get_vector_size()`, `get_collection_info()` and `EMBEDDING_DIMENSIONS` | Fail fast if the index dimension/metric ≠ the embedding model config. Existing startup paths (the AWS agent) never call it | `vectorstores/pinecone_store.py` |

**Reused unchanged**

- `Retriever` / `SearchResult` ([retriever/base.py](../../rag_core/src/rag_core/retriever/base.py)): the contract that `search_code` and `search_docs` wrap.
- `assess_confidence(scored, min_top_score)`: the threshold is already a per-call argument, so per-corpus thresholds are `code_doc_rag` YAML values on the normalized [0, 1] score scale.
- `run_evaluation` and the existing metrics (nDCG, Recall, MRR, precision).
- `parse_citations` (drops out-of-range `[N]` markers) and `GenerationConfig.system_prompt` (the prompt template).
- Reranker: disabled for this app, because its score is on a different scale from cosine.

**Handled inside `code_doc_rag`, not `rag_core`**

- `embed_field` / `payload_fields`: ingest builds `Document(page_content=<embedded text>, metadata={doc_id, ...payload})`. For `code-desc` the page content is the description and the code is metadata; for `code-raw` it is the code. `rag_core`'s file-oriented `Ingestor` is not used.
- Full payload lives in Pinecone metadata. There is no local document store in the MVP. Items over Pinecone's metadata size limit are truncated and counted in the ingestion report.
- Context budgets (§6.2) are counted in tokens by `code_doc_rag`. `rag_core`'s `build_context` budgets characters, so it is not reused for the budget step. Counting tokens needs a tokenizer dependency, which requires approval before it is added.
- BEIR-style dataset loading and sampling (CosQA, FreshStack), because the sampling rules are specific to this app.
- `Evidence` / `DiscoverItem` models, built from `SearchResult`.

`rag_core` does **not** own: planning, response modes, code validation, context assembly or sufficiency policy, or LangGraph orchestration.

### 4.2 `code_doc_rag` — owns

- Plan schema, planner prompt, graph
- Data models (`Evidence`, `DiscoverItem`, `GenerateOutput`, `AssistantResponse`, `SearchInput`, `SearchOutput`); `Evidence` is built from `rag_core`'s `SearchResult`
- Tool functions (`search_code`, `search_docs`) as thin wrappers over `rag_core` retrieval
- Parsing its own YAML (§9) and translating it into calls to the `rag_core` LLM and embedding factories
- Dataset loading, seeded sampling, the dataset config hash, and ingest document building (embedded text as `page_content`, payload as metadata), including the ingestion report
- Per-corpus thresholds (YAML values passed to `rag_core`'s `assess_confidence`)
- Context assembly policy (token budgets, ordering, ID assignment); `S#` labels are rendered from numeric `[N]` markers so `rag_core`'s `parse_citations` is reused
- Prompt templates for discover summaries and code generation
- Generation validator (citations, `ast.parse`)
- Sufficiency policy for each mode
- Description-generation job (index-time)
- Agent baseline and the eval harness for routing, generation and abstention

### 4.3 Backward-compatibility protection

The §4.1 changes must not alter any existing consumer (the AWS support agent, `rag_bench_eval`). Each is guarded by a test in `packages/rag_core/tests/`:

| Change | Test |
|---|---|
| `get_store(namespace=None)` | `PineconeVectorStore` is built with exactly the same kwargs as before when no namespace is given |
| `PineconeRetriever(id_key=...)` | The default still reads `chunk_id`; a custom key reads that key (extends `test_pinecone_retriever.py`) |
| `PerQueryResult.scores` | The field defaults to empty; existing `run_evaluation` output and `rag_bench_eval` result serialization are unchanged (extends `test_ir_runner.py`) |
| `paired_bootstrap_ci` | Hand-computed per-query vectors; identical systems give an interval containing 0; fixed seed gives identical output |
| `check_compatible` | Raises on a mismatched dimension or metric; `RagCore` construction never calls it |
| Cosine index creation | `create_collection(use_sparse=False)` requests a cosine metric; the default (dotproduct) is unchanged |
| Package boundary | `test_boundary.py` passes: `rag_core` imports nothing from `code_doc_rag` |

The PineconeStore maintenance methods (`count_by_file_hash`, `delete_by_source`, `list_sources`, `get_ingest_status`) query the default namespace only. `code_doc_rag` does not call them.

## 5. Data ingestion

### 5.1 Vector store layout

One Pinecone serverless index; all namespaces share the same embedding model.

| Setting | Value |
|---|---|
| Embedding model | `text-embedding-3-small` |
| Dimension | 1536 |
| Metric | cosine |
| Namespaces | `code-desc`, `code-raw`, `docs` |

At startup, `code_doc_rag` calls `PineconeStore.check_compatible(...)`, which checks that the index dimension and metric match the configured model; the app refuses to run if they don't. Every vector stores `embedding_model` in its metadata. A different embedding model for the baseline (future work) would require a separate index.

The index must be created with `create_collection(..., use_sparse=False)`. The default creates a dotproduct index, which would not match the cosine metric (and the [0, 1] score normalization) this design relies on.

**Vector ID and retrieval:** the vector ID is `doc_id` (unique within a namespace). The retriever is built with `PineconeRetriever(id_key="doc_id")` so `SearchResult.doc_id` is the corpus ID used by the qrels.

**Vector metadata:** `doc_id`, `source` (`code` | `docs`), `corpus`, `corpus_version`, `snapshot_date`, `title`, `uri`, `embedding_model`, `truncated`, `dataset_config_hash` (§9.2 rule 5), plus the payload fields. LangChain's Pinecone store keeps the embedded `page_content` under the key `text`, so that key is reserved; the docs chunk is stored as `chunk_text` in metadata.

Mapping to `Evidence` (§7):

| Corpus | Embedded (`text`) | `Evidence.text` | `Evidence.description` |
|---|---|---|---|
| `code-desc` | description | `code` metadata | `text` (the description) |
| `code-raw` | code | `code` metadata | None |
| `docs` | chunk | `chunk_text` metadata | None |

**Oversize payloads:** Pinecone limits per-record metadata (about 40KB). A payload over the limit is truncated, `truncated: true` is set, and the item is counted in the ingestion report. The item is kept, so qrels stay valid and `code-desc` / `code-raw` keep identical pools. Discover output shows the flag.

### 5.2 Code corpus: CosQA (CoIR)

- **Sizes come from config (§9.2).** MVP defaults: 200 test queries, pool of 5,000 items. 5,000 is also the stated upper bound for now; larger pools are backlog.
- **Queries:** the first `n_queries` of a seeded permutation of the CosQA **test** queries (nested sampling, §9.2).
- **Relevance:** only qrels with `score == 1` count as relevant.
- **Pool:** every relevant code item for the sampled queries, plus seeded random distractors from the CosQA corpus up to `pool_size` items in total. This is a reduced pool, so numbers can't be compared with published results.
- **Tuning:** thresholds and prompts are tuned only on the CosQA **valid** split (`tune_n_queries`).
- **Description generation:**
  - Input: the code only. No queries, and no few-shot examples from test.
  - Output: a 1–3 sentence description of what the function does.
  - Model: `gpt-4o-mini`, with a versioned prompt.
  - Cached to JSONL keyed by `sha256(code + provider + model + prompt_version)` (the same key as §9.1), so reruns are free and deterministic.
- `code-desc`: `page_content` is the description (this is what gets embedded); the full code is stored as the `code` metadata field. Retrieval returns description + code.
- `code-raw`: `page_content` is the code, truncated to the embedding model's input limit for embedding only; the full code is also stored as the `code` metadata field.

### 5.3 Documentation corpus: FreshStack LangChain

- Use FreshStack's provided chunks **as is**. Re-chunking would break the mapping to the relevance labels.
- **Docs-only restriction:** keep chunks from documentation files (`.md`, `.mdx`, `.rst`, `.ipynb` docs pages) and drop source-code chunks.
- **Queries:** keep only queries with at least one relevant chunk left after the restriction, then take the first `n_queries` of a seeded permutation (§9.2). A separate held-out sample (`tune_n_queries`), taken from the **tail** of the same permutation so it never overlaps the eval head, is used for threshold tuning.
- **Corpus size:** the full docs-only corpus is indexed by default (`max_corpus_chunks: null`). Capping it follows the same rule as the code pool: all relevant chunks for the sampled queries are always kept.
- **Relevance:** binary labels at the chunk level, derived from FreshStack's judgments. This is our adaptation; FreshStack's official metrics are nugget-based and differ.
- **Snapshot:** record the dataset version and the repo snapshot date in `corpus_version` and `snapshot_date`.
- Chunks fit within the embedding model's input limit; any that don't are truncated and counted in the ingestion report.

### 5.4 Ingestion outputs

Each ingest run writes a report: item counts, truncations (both embedding-input truncation and metadata-size truncation, the latter flagged `truncated: true`), dropped queries, the cost of description generation, the hashes of the resulting namespaces, and the dataset config hash stored with each namespace (§9.2).

## 6. Routing and execution

### 6.1 Plan schema

```python
class Plan(BaseModel):
    mode: Literal["discover", "generate"]
    sources: list[Literal["code", "docs"]]   # non-empty
    search_query: str                        # retrieval-friendly restatement
    rationale: str                           # one line, logged and not shown to the user
```

**Fixed rules, enforced after the planner runs (not trusted to the LLM):**
- `generate` always includes `code`; `docs` is added when the request mentions an API or library behavior. This is the planner's call, and it is evaluated.
- An empty `sources` list becomes `["code", "docs"]`.

### 6.2 Execution

1. **Plan:** one `gpt-4o-mini` structured-output call.
2. **Retrieve:** query the selected namespaces in parallel with `search_query`. Result counts come from `corpora.<name>.k` (default 5 each).
3. **Assemble:**
   - Remove duplicates by `doc_id`.
   - Keep results separate for each source; **never merge by raw score**.
   - Assign stable IDs `S1..Sn` (code first, then docs).
   - Apply each source's token budget.
4. **Sufficiency gate:** for each source, `strong` if top score ≥ that source's threshold, otherwise `weak`.
5. **Respond:**

| Mode | All requested sources strong | Some weak | All weak |
|---|---|---|---|
| Discover | Ranked results | Ranked results; weak ones labeled "low confidence" | "No strong matches", plus the best weak matches, labeled |
| Generate | Generate | Generate with the `partially_grounded` flag | Abstain, and suggest a narrower query |

### 6.3 Agent baseline

A tool-calling agent (`gpt-4o-mini`) with `search_code` and `search_docs`, plus the same generation template. For the routing comparison, its tool calls are mapped back to a `Plan` equivalent:
- **sources** = the tools it called
- **mode** = whether it produced code

## 7. Tool contracts

```python
class SearchInput(BaseModel):
    query: str
    k: int = 5

class Evidence(BaseModel):             # lives in code_doc_rag/models.py; built from rag_core's SearchResult
    doc_id: str
    source: Literal["code", "docs"]
    corpus: str                         # "cosqa" | "freshstack-langchain"
    score: float                        # normalized [0, 1] relevance (cosine mapped as (raw+1)/2), not raw cosine
    title: str | None
    uri: str | None                     # FreshStack file path / URL; None for CosQA
    text: str                           # code or chunk text (from Pinecone metadata)
    description: str | None             # code-desc only
    metadata: dict

class SearchOutput(BaseModel):
    results: list[Evidence]
    namespace: str
    strong: bool                        # sufficiency for this source

def search_code(inp: SearchInput) -> SearchOutput: ...
def search_docs(inp: SearchInput) -> SearchOutput: ...

class DiscoverItem(BaseModel):
    ref: str                            # "S1"
    doc_id: str
    source: str
    uri: str | None
    summary: str                        # LLM-written, one line
    low_confidence: bool

class GenerateOutput(BaseModel):
    code: str
    explanation: str
    citations: list[str]                # ["S1", "S3"]
    partially_grounded: bool
    warnings: list[str]                 # validator findings

class AssistantResponse(BaseModel):
    plan: Plan
    mode: str
    discover: list[DiscoverItem] | None
    generate: GenerateOutput | None
    abstained: bool
    evidence: list[Evidence]
    trace_id: str | None                # LangSmith
```

The tools are plain Python functions with no side effects. MCP exposure is future work and would wrap these functions unchanged.

## 8. Citations

- **IDs and links come from metadata, never from the LLM.** The LLM sees `[S#]` labels only.
- **Discover:** the summaries are generated; everything else is copied from `Evidence`.
- **Generate:** citations are at the block or function level. The model must return `citations` as a list of `S#` IDs.
- **Validator (deterministic), applied after generation:**
  1. Every cited ID exists in the evidence for this request.
  2. At least one citation is present (unless the request abstained).
  3. The code passes `ast.parse`.
- **On validator failure:** retry generation once with the failure message. If it still fails, return the output with `warnings` filled in and remove any invalid IDs. Never return an invalid citation silently.

## 9. Configuration

### 9.1 Main config

```yaml
# configs/code_doc_rag.yaml
llm:
  default:                          # reference configuration; all headline numbers use this
    provider: openai                # openai | ollama
    model: gpt-4o-mini
    temperature: 0
  roles:                            # optional per-role overrides; an unset role uses `default`
    planner: {}
    describer: {}
    summarizer: {}
    generator: {}
    agent: {}
    # Example ablation overrides (not enabled in the MVP):
    # describer: {provider: ollama, model: "qwen2.5-coder:14b"}
    # planner:   {provider: ollama, model: "qwen3:8b", think: false}
  providers:
    openai:
      api_key_env: OPENAI_API_KEY
    ollama:
      base_url: http://localhost:11434
      num_ctx: 8192
      concurrency: 2                # parallel requests; tune to VRAM (16 GB GPU)
embedding:
  provider: openai                  # fixed for the MVP; changing it changes the dimension -> new index
  model: text-embedding-3-small
  dimension: 1536
  metric: cosine
vector_store:
  provider: pinecone
  index: code-doc-rag
code_active: code_desc              # which code corpus search_code uses; eval retrieval runs both
corpora:
  code_desc:
    namespace: code-desc
    embed_field: description        # ingest: becomes page_content (what is embedded)
    payload_fields: [code, description]
    k: 5
    threshold: 0.0                  # normalized [0, 1] score; set from CosQA valid split
    context_budget_tokens: 2500
  code_raw:                         # baseline
    namespace: code-raw
    embed_field: code
    payload_fields: [code]
    k: 5
    threshold: 0.0                  # tuned separately: score distributions differ per variant
    context_budget_tokens: 2500
  docs:
    namespace: docs
    embed_field: chunk_text         # ingest: becomes page_content (what is embedded)
    payload_fields: [chunk_text, title, uri]
    k: 5
    threshold: 0.0                  # normalized [0, 1] score; set from FreshStack held-out sample
    context_budget_tokens: 3000
description_gen:
  prompt_version: v1
  cache_path: data/cache/descriptions.jsonl   # key includes provider, model and prompt_version
generation:
  max_validator_retries: 1
router:
  type: planner                     # planner | agent
runtime:
  timeout_s: 30
  retries: 2
```

Secrets (`OPENAI_API_KEY`, `PINECONE_API_KEY`, `LANGSMITH_*`) come from environment variables only.

**LLM role rules**
- Each role resolves to `provider` + `model` + parameters through the `llm` section; the default is gpt-4o-mini. The Ollama provider is supported in config and in the client layer, but **no Ollama model is used in any MVP run**.
- Ollama model tags are pinned in config (for example `qwen2.5-coder:14b`), and the resolved provider, model and tag are written into every eval result and every cache key.
- For Qwen3, `think: false` must be set for structured-output calls. If the resolved model rejects structured output or tool calling, startup fails with a clear message instead of silently falling back.
- The embedding model is deliberately not a per-role setting; it is shared by all namespaces (§5.1).
- A results table that mixes models must label each row with its role-to-model mapping.

### 9.2 Dataset size settings

```yaml
datasets:
  seed: 42                          # one seed drives all sampling below
  code:
    name: cosqa
    eval_split: test
    tune_split: valid
    n_queries: 200                  # eval queries
    pool_size: 5000                 # TOTAL indexed code items: relevant items + distractors
    tune_n_queries: 100             # valid-split queries, used only for thresholds and prompts
  docs:
    name: freshstack-langchain
    n_queries: 100
    tune_n_queries: 50              # non-overlapping with the eval queries
    max_corpus_chunks: null         # null = full docs-only corpus
```

**Sampling rules**
1. **Nested samples.** Queries are drawn as the first N of one seeded permutation, so the 200-query set is always a subset of a 500-query set. Results at different sizes are directly comparable.
2. **Pool construction.** All relevant items for the sampled queries (eval **and** tune, so both can be scored against the same index) are always included; the remaining `pool_size − |relevant|` slots are filled from a seeded permutation of the non-relevant items. If `pool_size < |relevant|`, ingestion fails with an error.
3. **Cost drivers.** `n_queries` mostly costs evaluation time (one embedding per query). `pool_size` drives description-generation cost and also retrieval difficulty, so it is printed beside every result table.
4. **Split safety.** `tune` commands read only `tune_split`; `eval` commands read only `eval_split`. Tuning against the eval split is refused, not warned about. The docs corpus has no named split: its tuning queries are the non-overlapping held-out sample (`tune_n_queries`), and the same refusal applies.
5. **Config hash.** Ingestion stores a hash of the dataset section (`seed`, sizes, splits) with each namespace. `eval` refuses to run when the stored hash does not match the current config, so a changed `n_queries` or `pool_size` forces a re-ingest. The description cache makes re-ingesting items it has already seen free.
6. **Confidence intervals.** Because larger N tightens the intervals, the report shows N next to each interval, and a tie is reported as a tie when the interval on the difference includes zero.

## 10. Error handling

| Failure | Behavior |
|---|---|
| Index dimension/metric mismatch (`PineconeStore.check_compatible`) | Fail at startup with a clear message |
| Payload over Pinecone's metadata size limit | Truncate, set `truncated: true`, count in the ingestion report; not an error (§5.1) |
| Planner output invalid or call fails | Fall back to `Plan(mode="discover", sources=["code","docs"])` and log it |
| One source's retrieval fails (timeout, API error) | Continue with the other source; add a warning; in generate mode, a code failure means abstain |
| Every retrieval fails | Return an error response, not an empty answer |
| OpenAI / Pinecone transient errors | Exponential backoff, `runtime.retries` attempts, timeout per call |
| Validator failure | One retry, then return with `warnings` (§8) |
| Description generation fails for an item | Skip and log; the ingestion report counts it; the item is left out of both `code-desc` and `code-raw` so the pools stay identical |

## 11. Evaluation

Everything runs with one command (`eval all`), uses fixed seeds, and writes results to `eval/results/<timestamp>/`.

| Area | Dataset | Metrics |
|---|---|---|
| Code retrieval | 200 CosQA test queries, ~5k pool | Recall@5/10, MRR@10, nDCG@10 for `code-desc` and `code-raw`; paired bootstrap 95% CI on the difference (`paired_bootstrap_ci` over per-query scores, `PerQueryResult.scores`; same queries and pool for both) |
| Doc retrieval | 100 FreshStack LangChain queries (docs only) | Recall@5/10, nDCG@10 |
| Routing | ~50 hand-labeled requests (single-mode, mixed, ambiguous) | Exact plan match; precision/recall for each source flag; mode accuracy; schema-valid rate; latency and cost per request; planner vs. agent |
| Generation | 20 tasks | Parse rate; citation validity; share of outputs with ≥1 citation; `partially_grounded` rate |
| Abstention | 10 off-corpus requests plus the answerable set | Correct-abstain rate; false-abstain rate |

**Reporting rules:**
- With 50 routing cases, each case is worth 2 points. Small planner-vs-agent gaps are reported as ties; the comparison then rests on latency, cost and failure categories.
- Routing failures are grouped into categories (wrong mode, missing source, extra source, invalid output).
- Every results table states that pools are reduced and that the doc relevance labels are our adaptation.
- Every results table also states the sample sizes (`n_queries`, `pool_size`), the seed, and the role-to-model mapping used (§9.1).

## 12. Acceptance criteria

The MVP is done when all of these hold:

1. `eval retrieval` reproduces the code and doc retrieval tables from a clean run, with the same numbers for the same seed and cache.
2. `code-desc` and `code-raw` are evaluated on the **same** pool and queries; no thresholds or prompts are tuned on test data.
3. The planner produces a schema-valid plan for 100% of routing cases; `generate` always includes `code` (unit-tested).
4. The routing report compares planner and agent on accuracy, latency, cost and failure categories.
5. Citation validity is 100% on returned generate outputs (invalid IDs are never returned without a warning).
6. Parse rate, abstention rates and per-source retrieval metrics are reported, with no pass/fail targets set in advance.
7. Index compatibility is checked at startup via `PineconeStore.check_compatible` (unit-tested with a mismatched config).
8. New-package tests pass in CI; the CLI demo commands run from a clean clone with only the documented environment variables.
9. The §4.3 backward-compatibility tests pass, and the full `uv run pytest` stays green, so the AWS support agent and `rag_bench_eval` are unaffected.

## 13. Interview demo (~10 minutes)

1. **Framing (30 s):** a grounded coding assistant; two design bets, each measured against a baseline.
2. **Discover code:** run a CosQA-style query and show `code-desc` and `code-raw` results side by side. Say that the example was chosen in advance, then point to the full table.
3. **Mixed request:** "how do I X with LangChain, and write a function that Y". Show the plan JSON, the parallel retrieval, code with `[S#]` citations and the validator result.
4. **Off-corpus request:** show the abstention.
5. **Results:** retrieval table with confidence intervals; planner vs. agent; generation and abstention statistics.
6. **Stated limitations:**
   - Benchmark subsets with reduced pools; not comparable to leaderboards.
   - The doc relevance labels are adapted from FreshStack.
   - The routing set is small and was written by the author.
   - Generated code is checked for syntax only, never executed.
   - Not an AWS-domain corpus; not deployed.

## 14. Future enhancements

- **Local-model ablations (Ollama, config already supports them):**
  - Describer: `qwen2.5-coder:14b` vs. gpt-4o-mini. Question: does the describer model change `code-desc` retrieval quality?
  - Planner and agent: `qwen3:8b` (thinking disabled) vs. gpt-4o-mini, as a 2×2 against planner and agent routing. Question: does the planner-vs-agent conclusion hold with a small local model?
  - Reported as labeled extra rows next to the gpt-4o-mini reference, never as a replacement.
- **Scale:** pools above 5,000 items (the FreshStack corpus is unaffected).
- **Retrieval (decided Sprint 2 phase 0):** RRF fusion of `code-desc` and `code-raw` is **no longer deferred**: either-hits@10 was 0.86 vs. 0.76 best single (gate: +0.05), and fused nDCG@10 on the eval split is 0.520 vs. 0.469 (`code-desc`, CI excludes 0) and 0.510 (`code-raw`, CI includes 0). `code_active` stays `code_desc`; wiring `code-fused` into `search_code` is not done yet. Still deferred: hybrid BM25 + dense; doc2query (several representative queries per function) as an ablation; a code-specific embedding model (needs its own index); reranker tuning; query rewriting.
- **Corpus:** AWS-domain code (boto3, `buildspec.yml`), with the botocore check for made-up API calls; FreshStack temporal-drift re-evaluation on a newer snapshot.
- **Generation:** execution-based evaluation (moto for AWS code); LLM-as-judge.
- **Integration:** MCP adapter exposing `search_code` / `search_docs`; the support agent calling `search_code`; Streamlit tab; deployment.

## 15. Proposed folder structure

```
packages/
├── rag_core/                     # no new files; four modified files (§4.1)
│   └── src/rag_core/
│       ├── vectorstores/pinecone_store.py  # get_store(namespace=None); check_compatible()
│       ├── retriever/pinecone.py           # PineconeRetriever(id_key="chunk_id")
│       ├── evals/metrics.py                # paired_bootstrap_ci
│       └── evals/ir_runner.py              # PerQueryResult.scores (default empty)
└── code_doc_rag/
    ├── src/code_doc_rag/
    │   ├── config.py
    │   ├── models.py             # Evidence, DiscoverItem, GenerateOutput, AssistantResponse, Search*
    │   ├── plan.py               # Plan schema + rules enforced after planning
    │   ├── planner.py
    │   ├── tools.py              # search_code, search_docs
    │   ├── context.py            # assembly, IDs, budgets
    │   ├── sufficiency.py
    │   ├── responders/
    │   │   ├── discover.py
    │   │   └── generate.py
    │   ├── validator.py          # citation + ast checks
    │   ├── graph.py              # LangGraph fixed graph
    │   ├── agent_baseline.py
    │   ├── prompts/              # versioned templates
    │   ├── ingest/
    │   │   ├── common.py         # seeded sampling, dataset config hash, ingestion report
    │   │   ├── cosqa.py          # load + sample + build documents
    │   │   ├── freshstack.py     # load + sample + build documents
    │   │   └── describe.py       # description generation + cache
    │   └── cli.py
    ├── eval/
    │   ├── datasets/
    │   │   ├── routing.jsonl
    │   │   ├── generation.jsonl
    │   │   └── unanswerable.jsonl
    │   ├── run_routing.py
    │   ├── run_retrieval.py
    │   ├── run_generation.py
    │   └── results/              # gitignored
    ├── configs/code_doc_rag.yaml
    └── tests/
```

## 16. Decisions assumed (confirm or change)

1. "200 examples" means 200 CosQA test **queries**, with a reduced pool of 5,000 code items (the maximum for now). Both are config values (§9.2).
2. FreshStack eval uses 100 queries, a docs-only corpus, and binary chunk-level labels.
3. `gpt-4o-mini` for every LLM role (confirmed default); `text-embedding-3-small` (1536, cosine) for all namespaces.
4. Ollama is supported in config but unused in the MVP; local ablations are in the backlog (§14). Target hardware is a 16 GB RTX 4090, which fits a 4-bit 14B model.
5. CosQA items have no URLs, so code discovery shows `doc_id` instead of a link.
