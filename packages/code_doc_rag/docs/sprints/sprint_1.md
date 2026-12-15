# Sprint 1 — Data and Index Foundation

Sprint 1 of 4 · Estimate ≈ 5 h 30 min · Reference: `design.md` §4 (incl. §4.3), §5, §9, §10, §11

## Goal

Get both benchmark corpora ingested into one Pinecone index (`code-desc`, `code-raw`, `docs`) and be able to measure retrieval quality on them with one command.

**Runnable end state**
- `code-doc-rag ingest --corpus all` builds the three namespaces (payloads in Pinecone metadata, no local document store) and an ingestion report.
- `code-doc-rag eval retrieval` prints Recall/MRR/nDCG for `code-desc` vs. `code-raw` (same queries, same pool) and for `docs`.

## Dependencies

- None on earlier sprints.
- Needs: `OPENAI_API_KEY`, `PINECONE_API_KEY`, a working `uv` environment, and an existing `rag_core` package to extend.
- Fixing the old, broken `rag_core`/support-agent tests is out of scope. CI runs the tests added in these sprints plus the `design.md` §4.3 `rag_core` tests; the full `uv run pytest` is checked before the commit message is drafted (CLAUDE.md), against the baseline recorded in Phase 0.

## Phase 0 — Setup and verification (≈ 55 min)

- [x] Create the package skeleton from `design.md` §15 (empty modules are fine); wire `ruff`, `pytest` and a CI job for the new tests and the §4.3 tests
- [x] Run `uv run pytest` now and record which existing tests already fail (the baseline), so any later failure is attributable to this work
- [x] Verify CosQA (CoIR) on Hugging Face: field names, `score` column, test/valid splits, and that queries are natural language
- [x] Verify FreshStack LangChain (time-box 45 min):
  - corpus size and chunk size
  - a field or path that identifies documentation files vs. source code
  - how relevance maps to chunks (nugget-level judgments → binary chunk label); write the rule down
  - if the labels can't be mapped cleanly, stop and switch to the fallback benchmark (CodeRAG-Bench library docs) and update `design.md` §5.3 and §16
- [x] `config.py`: load and validate the YAML from §9.1 and §9.2 (pydantic); resolve each LLM role to provider + model
- [x] Read `rag_core`'s `llm/factory.py` and `embeddings/factory.py`: do they cover OpenAI, Ollama (OpenAI-compatible base URL) and structured output? Reuse them (design §4.2). Write `llm.py` only for the gap: resolving each role to provider + model + parameters
  - *If `llm.py` is needed, it is a deviation from §15: add it to the folder structure.*

## Phase 1 — `rag_core` changes and shared ingest helpers (≈ 1 h 30 min)

`rag_core` (additive; design §4.1, tests per §4.3):
- [x] `PineconeStore.get_store(namespace=None)`: unchanged when `None`
- [x] `PineconeRetriever(id_key="chunk_id")`: new optional parameter
- [x] `PineconeStore.check_compatible(embedding_model, metric)`: fail fast with a clear message; not called from existing paths
- [x] `paired_bootstrap_ci` in `evals/metrics.py`, and `PerQueryResult.scores` (default empty) filled in `run_evaluation`
- [x] Tests (§4.3): same `PineconeVectorStore` kwargs with no namespace; default `chunk_id` and custom `id_key`; `PerQueryResult.scores` default and unchanged serialization; bootstrap on hand-computed vectors (identical systems contain 0, fixed seed is deterministic); mismatched dimension/metric raises and `RagCore` never calls it; `create_collection(use_sparse=False)` is cosine; `test_boundary.py` passes

`code_doc_rag`:
- [x] `models.py`: `Evidence` and the other §7 models
- [x] `ingest/common.py`: seeded sampling helpers
  - nested query samples (first N of a seeded permutation)
  - tune and eval samples are disjoint
  - pool builder: all relevant items for sampled queries, then seeded distractors up to `pool_size`; error if `pool_size` < relevant count
  - dataset config hash (§9.2 rule 5)
- [x] Unit tests: sampling nesting, relevant-items-always-in-pool, pool-size error, stale config hash

## Phase 2 — CosQA ingestion and descriptions (≈ 1 h 30 min)

- [x] `ingest/describe.py`: async description generation
  - input is the code only (no queries, no examples from test)
  - prompt `v1`, 1–3 sentences
  - concurrency limit, retries with backoff, per-item failure is skipped and counted
  - cache JSONL keyed by `sha256(code + prompt_version + provider + model)`
- [x] Smoke-test on ~20 items and read the outputs before scaling up
- [x] **Start the full pool run in the background** (≈ 5,000 items) and continue with Phase 3 while it runs  
  _Done: 5,000 of 5,000 described, 0 failed, 926,685 in / 289,046 out tokens (≈ $0.31)._
- [x] `ingest/cosqa.py`: load CosQA (keep only `score == 1` as relevant), sample eval and tune queries, build the pool, apply the config hash
- [x] Create the index with `create_collection(..., use_sparse=False)` (cosine); run `check_compatible` before upserting  
  _Done in the live ingest: index `code-doc-rag`, passed `check_compatible`._
- [x] Build the namespaces (`Document` per item, upsert with `ids=doc_id`):  
  _Done in the live ingest: `code-desc` 5,000 docs, `code-raw` 5,000 docs (report: `data/ingest/ingestion_report.md`)._
  - `code-desc`: `page_content` = description; the full code in the `code` metadata field
  - `code-raw`: `page_content` = code (truncate for embedding to the input limit, count truncations); the full code in `code`
  - a payload over Pinecone's metadata limit is truncated, flagged `truncated: true` and counted (§5.1); the item is kept
  - an item whose description failed is left out of **both** namespaces
- [x] Vector metadata as in §5.1 (`doc_id`, `source`, `corpus`, `corpus_version`, `snapshot_date`, `embedding_model`, `title`, `uri`, `truncated`, payload fields)

## Phase 3 — FreshStack ingestion (≈ 1 h)

- [x] `ingest/freshstack.py`: docs-only filter; drop queries with no relevant docs chunk left; sample eval and tune queries
- [x] Print the chunk count and estimated embedding tokens **before** embedding (cost check)
- [x] Embed and upsert into the `docs` namespace (`page_content` = chunk; chunk text also stored as `chunk_text` metadata); record `corpus_version` and `snapshot_date`  
  _Done in the live ingest: 13,564 chunks, about 17.5M tokens (≈ $0.35 est.)._
- [x] Namespace-level skip (idempotent re-ingest): before clearing a namespace, skip it if its stored `dataset_config_hash` equals the current one and it already holds every expected id; `--force` clears and rebuilds anyway. Applies to `code-desc`, `code-raw` and `docs`; the report says which namespaces were skipped. Unit-tested with a fake store (skip on match, rebuild on hash mismatch, on a missing id, and with `--force`). This replaces the unconditional clear in `upsert_namespaces` (Phase 2).
- [x] `code-doc-rag ingest` CLI command; write the ingestion report (§5.4): counts, truncations (embedding input and metadata size), dropped queries, description cost, namespace hashes, dataset config hash

## Phase 4 — Retrieval eval (≈ 30 min)

- [x] Verify the metric registry in `evals/ir_runner.py` has `recall@5` and `@10`, `mrr@10`, `ndcg@10`; add any missing key (design §11)
- [x] `eval/run_retrieval.py`: build `PineconeRetriever(id_key="doc_id")` per namespace and call `run_evaluation` (no tools yet); run `code-desc` vs. `code-raw` on identical queries; run `docs`
- [x] Compute the paired bootstrap 95% CI on the `code-desc` − `code-raw` difference from `PerQueryResult.scores`
- [x] Refuse to run if a namespace's stored config hash differs from the current config
- [x] Write results to `eval/results/<timestamp>/` (JSON + Markdown table) including `n_queries`, `pool_size`, seed and the role-to-model mapping

## Deliverables

- `rag_core` additions (four, all backward compatible): namespace on `get_store`, `id_key` on `PineconeRetriever`, `check_compatible`, `paired_bootstrap_ci` + `PerQueryResult.scores`
- `code_doc_rag`: `Evidence` models, sampling helpers, CosQA and FreshStack ingest
- Three populated namespaces, the description cache, and an ingestion report
- `ingest` and `eval retrieval` CLI commands
- First retrieval results table (description index vs. raw-code index; docs)

## Acceptance criteria

- [ ] `ingest` runs from a clean state with only the documented environment variables
- [ ] `code-desc` and `code-raw` contain **the same item IDs**
- [ ] Re-running `ingest` makes no new description calls (cache hits only)
- [x] `eval retrieval` runs end to end and two runs with the same seed and cache differ by at most 0.02 on every reported number (checked with `code-doc-rag eval compare`)  
  _Verified live: runs 034034 vs 035842, 0 numbers beyond ±0.02 (results are unrounded; earlier raw differences were ≤ 0.005)._
- [x] A mismatched index dimension/metric or a stale config hash stops the run with a clear error (unit-tested)
- [ ] The §4.3 backward-compatibility tests pass, and `uv run pytest` shows no failures beyond the Phase 0 baseline
- [ ] No query from the tune split appears in the eval sample, and vice versa
- [ ] The FreshStack label-mapping rule and file-type filter are documented in the ingestion report or README

## Deferred (not in this sprint)

- Thresholds (Sprint 2), summaries and tools (Sprint 2), planner (Sprint 3)
- Token-counted context budgets (design §6.2): needs a tokenizer dependency, which requires approval before it is added
- Local-model runs, larger pools, reranker tuning, hybrid search

## If behind (cut in this order)

1. Reduce the FreshStack eval queries to 50 for now (the config value, not code)
2. Report docs retrieval with Recall only; add nDCG in Sprint 2
3. Never cut: the `code-raw` baseline or the cache
