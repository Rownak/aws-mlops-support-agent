# rag_core refactoring — replace with ragwire's structure

Reference architecture: `references/ragwire/ragwire_design.md`.

This supersedes the earlier incremental-adoption plan. Decision: fully replace
rag_core's code and directory structure with ragwire's, rather than layering
ragwire patterns onto the existing dataclass-based engine.

---

## Phase 1 — Structural replacement (DONE)

Replaced rag_core's modules and directory layout with ragwire's, keeping the
package name `rag_core` and two deliberate exceptions:

- `vectorstores/pinecone_store.py` — ragwire's `QdrantStore` method surface
  (`set_collection`, `get_store`, `create_collection`, `file_hash_exists`,
  `count_by_file_hash`, `get_ingest_status`, `delete_by_file_hash`,
  `delete_by_source`, `list_sources`, `get_collection_info`,
  `get_vector_size`), reimplemented against Pinecone instead of Qdrant.
  Qdrant-only facet/payload-index methods (`create_payload_indexes`,
  `get_field_values`) have no Pinecone equivalent and were not ported.
- `retriever/confidence.py` — kept from the old rag_core (needed later by the
  AWS support agent), adapted to take `(document, score)` tuples instead of
  the deleted `RetrievedChunk`, and with the `langsmith.traceable` decorator
  dropped (ragwire has no LangSmith dependency). Originally landed in its own
  `retrieval/` package; later consolidated into `retriever/` alongside
  `hybrid.py`/`rerank.py` since a package holding one module was redundant.

New module `llm/factory.py` was added (mirroring `embeddings/factory.py`)
because ragwire's config schema has an `llm:` block but the vendored
reference never included a chat-model factory to match it — `AnswerGenerator`
needs a real LangChain chat model, not `None`.

Final layout:

```text
src/rag_core/
├── config.py            # ragwire's Config: YAML + ${VAR} env resolution, dot-notation get()
├── pipeline.py           # RagCore facade: sync() / query(), wires every module below
├── sources/              # Source ABC + lazy REGISTRY; local.py, s3.py
├── loaders/              # markitdown_loader.py
├── processing/           # hashing.py, splitter.py
├── embeddings/           # factory.py
├── llm/                  # factory.py (NEW — no ragwire equivalent existed)
├── vectorstores/         # pinecone_store.py (rewritten from qdrant_store.py)
├── retriever/            # hybrid.py, rerank.py, confidence.py (KEPT from old rag_core, adapted)
├── generation/           # answer.py, generator.py, ask.py
├── evals/                # runner.py (adapted to the new scored-document shape)
└── observability.py      # unchanged
```

Deleted: old `config.py` (frozen dataclasses), `sources.py`, `chunking/`,
`vectorstore/` (singular), `generation/prompts.py`, the old
`retrieval/retriever.py` (`RetrievedChunk`).

`tests/test_boundary.py` needed no changes — the domain-independence guard is
purely structural (AST-based, doesn't reference specific modules). The rest
of the test suite was rewritten for the new shapes; 95 tests pass.

`config.example.yaml` and `pyproject.toml` were rewritten: Pinecone +
markitdown are now required dependencies; ollama/openai/google/s3/rerank/
cohere/hybrid are optional extras, matching ragwire's per-provider optional-
dependency pattern.

---

## Phase 2 — Restore rag_core's two production properties

The replacement in Phase 1 traded away two things the old rag_core had that
ragwire's reference didn't. Both are needed before this is production-ready
for the AWS support agent (or any other project consuming rag_core), and are
independent, mergeable steps.

### 2.1 — Frozen dataclasses with env > yaml > default precedence (DONE)

**Problem:** `config.py` was ragwire's `Config` — an untyped dict wrapper with
dot-notation `get("a.b", default)`. No validation, no fail-fast on missing
required settings, and secrets had no enforced separation from corpus-shaped
settings (nothing stopped someone writing `api_key:` into `config.yaml`, only
convention).

**Resolution:** `config.py` now has two layers. `Config` (ragwire's original
loader: raw YAML + `${VAR}` env-placeholder resolution) is kept as-is for
free-form dot-notation access. On top of it, `RagConfig` — a frozen dataclass
tree (`EmbeddingConfig`, `LLMConfig`, `VectorStoreConfig`, `SplitterConfig`,
`RetrieverConfig`, `GenerationConfig`, `SourceSpec`) built by
`RagConfig.from_config(Config(...))` / the `load_config(path)` convenience
function:

- Every field is resolved **env var > config.yaml > built-in default** via a
  shared `_env_or()` helper, same rule as the old `config.py`.
- `RagConfig._validate()` collects every missing required secret into one
  `RuntimeError` rather than failing on the first: `PINECONE_API_KEY` (unless
  `vectorstore.host` is set, i.e. Pinecone Local/self-hosted), plus
  `OPENAI_API_KEY`/`GOOGLE_API_KEY` when `embeddings.provider`/`llm.provider`
  is `openai`/`google`. Ollama needs no key and is never required.
- Secrets are read only from the environment — `api_key` fields pull from
  `os.environ`, never from a value written in `config.yaml`.
- `${VAR}` placeholder resolution is preserved for anything not promoted to a
  typed field (e.g. `sources[].aws_access_key_id`), since those still go
  through the underlying `Config`.
- Each nested dataclass exposes `.as_dict()`, so `get_embedding()`,
  `get_llm()`, and `PineconeStore()` — all of which take a plain dict — needed
  **no changes**. Only `RagCore.__init__`/`sync()`/`query()` in `pipeline.py`
  were updated, from `self.config.get("x.y", default)` to typed attribute
  access (`self.config.retriever.top_k`, etc.).
- `describe(cfg)` renders the whole tree with API keys masked to `(set)` /
  `(not set)`, for logging/debugging.

New tests in `tests/test_rag_config.py` cover precedence, per-provider
required-secret validation (including the "all missing at once" case), and
the `SourceSpec`/`as_dict()` round-trip. `config.example.yaml` needed no
changes — `RagConfig` parses the same shape Phase 1 already established.

### 2.2 — Function-level seams for agent control flow (DONE)

**Problem:** `RagCore.query()` (`pipeline.py`) inlined retrieval, reranking,
and generation as one method. An agent (the AWS support agent's LangGraph
graph) needs to call retrieval and confidence-scoring as a separate step from
generation — e.g. to escalate to a Jira ticket draft instead of generating an
answer when `assess_confidence` says the match is weak — without duplicating
`RagCore`'s internals or going through the facade at all.

**Resolution:** Ported the shape of `references/ragwire/pipeline/pipeline.py`'s
`RAGWire.retrieve()`/`query()`/`aquery()` — "candidate-pool widen → optional
rerank → generate" — trimmed to what rag_core actually has:

- **`retriever/retrieve.py`** (new): a standalone `retrieve(question,
  vectorstore, cfg, top_k=None) -> list[tuple[Document, float]]`. Always
  calls `vectorstore.similarity_search_with_score` (needed for the score
  `assess_confidence` reads), widens to `resolve_fetch_k(cfg.rerank, top_k)`
  when a reranker is configured, reranks, and re-pairs each document with its
  `rerank_score`. Raises `ValueError` for `search_type: "mmr"`, since
  LangChain's MMR search has no scored variant and so can't produce the
  `(document, score)` pairs confidence scoring needs — `mmr_search()` in
  `hybrid.py` is still there for whoever wants diversity over a confidence
  signal. Dropped everything metadata-filter-related (`filters`,
  `_build_qdrant_filter`, `_normalize_filters`, `auto_filter`,
  `_extract_filters_from_query`) — those depend on ragwire's
  metadata-extraction/schema system, which rag_core does not have;
  `_build_qdrant_filter` is also Qdrant-specific with no Pinecone equivalent.
- **`RagCore.retrieve_with_confidence(question, k=None)`** (new): the actual
  agent-facing seam — calls `retrieve()` then `assess_confidence()`, returns
  `(documents, confidence)`. This is what ragwire's version doesn't have
  (RAGWire has no confidence heuristic) and is the hook the AWS support agent
  needs for escalation routing: call this directly, inspect
  `confidence.is_confident`, and only reach `generate()` when it's worth it.
- **`RagCore.query()`** is now a thin composition:
  `retrieve_with_confidence()` → `generator.generate()`. Still always
  generates regardless of confidence (system prompt makes the model admit
  gaps, useful for tuning) — an agent that wants to skip generation on low
  confidence calls `retrieve_with_confidence()` directly instead.
- **`RagCore.aquery()`** (new): same composition, awaiting
  `generator.agenerate()`.
- `retrieve`, `assess_confidence`, and `generate`/`agenerate` are each
  independently importable and callable outside `RagCore` — the facade
  composing them is convenience, not the only entry point.

Not ported from `pipeline/pipeline.py` (out of scope — rag_core has no
matching implementation to attach them to): `_initialize_llm`'s
provider-routing beyond what `llm/factory.py` already covers, metadata
extraction/schema (`extract_metadata`, `filter_fields`, `_stored_values`,
`discover_metadata_fields`, `get_field_values`), `hybrid_search()` (thin
wrapper not needed separately from `retrieve()`), `sync()`'s
`_sync_deletions`/duplicate-page-dropping (PageLoader-dependent, not
implemented here), and `get_stats()`.

New tests: `tests/test_retrieve.py` (the standalone function — top_k
override, MMR rejection, reranker widening/re-pairing) and
`tests/test_pipeline.py` (`retrieve_with_confidence`/`query`/`aquery`
composition, `RagCore` built via `__new__` with fakes injected so no
provider client is actually constructed). 118 tests pass total.
