# Sprint 1 — Phase 0 execution log (2026-12-13)

## 1. Package skeleton, ruff, pytest, CI
- Created `packages/code_doc_rag` per design §15: `pyproject.toml`, `src/code_doc_rag/**` (empty modules; `cli.py` has a stub `main`), `eval/`, `configs/`, `tests/`.
- Deps (approved): `rag-core[openai]`, `datasets`, `pydantic`, `pyyaml`. `uv lock` added the member.
- Root `pyproject.toml`: added `code-doc-rag` to dependencies, sources and `testpaths`.
- `.gitignore`: `packages/code_doc_rag/eval/results/`. Downloaded data lives in `data/` (already ignored).
- `test_boundary.py`: added `code_doc_rag` to `PROJECT_PACKAGES` so rag_core can never import it.
- CI: new `code-doc-rag` job in `.github/workflows/ci.yml`: ruff (check + format) on the new package only, plus pytest on `packages/code_doc_rag/tests` and `test_boundary.py`. The Phase 1 job step must list each §4.3 test file as it is written. The existing workspace job is untouched (it is red: `ruff check .` reports 183 errors).
- Note: the ci.yml push trigger is `master, v2-*`; this branch (`v5.0-code-doc-rag`) only runs CI on pull requests.

## 2. Baseline (`uv run pytest`, before any code_doc_rag code)
- Result: **1 failed, 322 passed.**
- Existing failure: `packages/aws_mlops_support_agent/tests/test_settings.py::test_rag_config_loaded_from_project_config_yml`. It expects `{"codebuild"}` as sources, but `config.yml` now also enables AmazonECR, codepipeline and codedeploy (the test is stale).
- Environment caveat: the workspace could not be resolved at all until `packages/code_doc_rag/pyproject.toml` existed (glob `packages/*`), so the baseline was taken right after the skeleton (no logic). `test_markitdown_loader.py` fails only when the `rag-core[ingest]` extra (markitdown) is missing from the venv; with it installed it passes.
- After Phase 0 changes: 1 failed (same one), 335 passed (+13 config tests).

## 3. CosQA (`CoIR-Retrieval/cosqa`) — verified
- Files: `corpus/`, `queries/`, `data/{train,valid,test}` parquet. Corpus: 20,604 items (`_id`, `text` = code, `language`, `partition`, `title` empty). Queries: `_id`, `text`.
- Qrels columns: `query-id`, `corpus-id`, `score` (int). **test = 500 rows, valid = 500 rows, every score is 1**; only `train` has score 0 (10,584) and 1 (9,020). So the `score == 1` filter is a no-op for test/valid; it matters only if train is used.
- Exactly one relevant item per query; all relevant IDs exist in the corpus. 200 eval + 100 tune queries are available from the two splits.
- Code length: median 236 chars, max 6,395 chars. No URLs (matches decision 5).
- **Queries are web-search style, not full sentences** (for example "python check file is readonly", "sort by a token in string python"). They are natural language in the sense of describing intent, but terse and keyword-like. Worth stating in results.

## 4. FreshStack LangChain (`freshstack/corpus-oct-2024`, `freshstack/queries-oct-2024`, config `langchain`) — verified
Time spent: well inside the 45 min box. **No fallback needed.**
- **Corpus:** 49,514 chunks, 71 MB download, avg 4,100 chars (about 1,000 tokens), max 21,824 chars. Fields: `_id`, `text`, `metadata{url, start_byte, end_byte}`. Chunks are byte ranges of files from several repos (langchain, langchainjs, llama_index, transformers, openai-cookbook, ...).
- **Queries:** 203 (`test` split only), fields `query_id`, `query_title`, `query_text`, `nuggets[{_id, text, relevant_corpus_ids, non_relevant_corpus_ids}]`, `answer_text`.
- **Docs vs. code:** there is no explicit field. The only signal is the file extension of `metadata.url`. Rule chosen: **extension in `.md`, `.mdx`, `.rst`, `.ipynb`, and chunk text at least 20 characters** (67 near-empty chunks exist; none is relevant).
  - Result: 13,631 doc chunks (28% of the corpus), roughly 14M tokens to embed. Longest doc chunks are about 2,000 tokens, so none exceeds the 8,191 embedding limit.
  - `.txt` is excluded: it is mostly `requirements.txt`/licence files. `.md` licence/changelog files are kept (373 chunks, none relevant) to avoid an arbitrary name list.
  - Alternatives measured: md/mdx/rst only (no notebooks) leaves 5,821 chunks and only 146 queries with a relevant chunk; adding a docs-path test for notebooks changes almost nothing (184 vs. 186 queries) and adds a rule to defend. Notebooks matter: 450 of the 1,547 relevant chunks are `.ipynb`.
- **Label mapping rule (to repeat in the ingestion report/README):** a chunk is relevant to a query if it appears in `relevant_corpus_ids` of **at least one** of the query's nuggets (union over nuggets), then restricted to the docs-only chunks. Binary label, no grading. `non_relevant_corpus_ids` is **not** used as negatives: the same chunk is listed as relevant for one nugget and non-relevant for another in 3,896 cases, so it only means "judged not relevant to that nugget".
- **Coverage:** 203 queries, all have at least one relevant chunk before filtering (mean 10.9). After the docs-only filter, **186 queries keep at least one relevant chunk** (mean 5.4 relevant chunks each, 684 relevant chunks in total). That covers `n_queries` 100 + `tune_n_queries` 50 = 150.
- Cost estimate for the Phase 3 check: about 14M embedding tokens for the full docs-only corpus.

## 5. `config.py`
- `Config` pydantic model for §9.1 and §9.2, loaded with `load_config(path)`; `configs/code_doc_rag.yaml` is the design YAML verbatim (plus the dataset section).
- Validation: unknown keys rejected; embedding dimension must match `rag_core`'s `EMBEDDING_DIMENSIONS`; unique namespaces; all three corpora present; `code_active` is `code_desc` or `code_raw`; thresholds in [0, 1]; `embed_field` is in `payload_fields`; eval and tune splits differ; `pool_size >= n_queries`; a role override that changes provider must also name a model. Role overrides are resolved at load time, so a bad override fails at startup.
- `Config.resolve_llm(role)` returns a `ResolvedLLM` (provider, model, temperature, think, Ollama settings). It holds no secret: `factory_config()` reads the API key from the env var at call time and raises a clear error if missing. `role_models()` gives the role-to-model mapping for result tables.
- Tests: `tests/test_config.py` (13 tests, all pass).

## 6. `rag_core` factories — reuse decision
- `llm/factory.get_llm(config, **kwargs)` covers OpenAI (`ChatOpenAI`) and Ollama (`ChatOllama` with `base_url`, `num_ctx`). Both classes expose `with_structured_output`. `think: false` maps to `ChatOllama(reasoning=False)`, which `get_llm` passes through `**kwargs`.
- `embeddings/factory.get_embedding(config)` covers OpenAI `text-embedding-3-small`.
- The only gap (role -> provider + model + parameters) lives in `config.py` (`ResolvedLLM.factory_config()` / `factory_kwargs()`).
- **Decision: no `llm.py` is needed, so no deviation from the §15 folder structure.** Ollama is reached through its native client, not an OpenAI-compatible URL; the design's `base_url: http://localhost:11434` is the native endpoint.

## Open design questions (for the user)
1. **CosQA tune queries and the pool.** §9.2 builds the pool from the *eval* queries' relevant items plus distractors. Thresholds and prompts are tuned on 100 *valid* queries, but their relevant items would not be in the index. Proposed: the pool contains the relevant items of the eval and tune queries (200 + 100) plus distractors up to `pool_size`, and the config hash covers both.
2. **CosQA `partition` column.** Distractors can be drawn from any partition. Proposed: from the whole corpus except relevant items of the sampled queries.
3. **FreshStack docs rule.** Confirm rule A above (md/mdx/rst/ipynb, no `.txt`, at least 20 characters).

## Stage / commit
Staged only; not committed. Draft message:

```
Sprint1_Phase0: code_doc_rag skeleton, config, dataset verification

- New workspace package code_doc_rag (design §15 skeleton), ruff + scoped CI job
- config.py: pydantic validation of §9.1/§9.2, per-role LLM resolution
- Verified CosQA and FreshStack LangChain; label-mapping rule in the execution log
- Baseline: 1 pre-existing failure (aws support agent test_settings)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
```

---

# Phase 1 — `rag_core` changes and shared ingest helpers (2026-12-13)

## Decisions (asked and confirmed)
- **Pool includes tune relevant items.** `build_pool` gets the relevant items of eval **and** tune queries, so thresholds are tuned against an index that contains their answers. Design §9.2 rule 2 updated.
- **Docs tune queries come from the tail** of the seeded permutation, eval from the head: disjoint, and eval can grow to any N without touching tune. Design §5.3 updated.
- Distractors come from every non-relevant corpus item (CosQA `partition` ignored).
- `Plan` (schema only) added to `plan.py` because `AssistantResponse` needs it; the §6.1 post-planner rules stay in Sprint 3.

## `rag_core` (all additive)
- `PineconeStore.get_store(use_sparse=False, namespace=None)`: `namespace` is passed to `PineconeVectorStore` only when not `None`; `use_sparse` stays the first positional argument.
- `PineconeRetriever(..., id_key="chunk_id")`.
- `PineconeStore.check_compatible(embedding_model, metric)`: `ValueError` for an unknown model, a missing index, a dimension mismatch or a metric mismatch. Never called by `rag_core` (an AST test enforces it).
- `paired_bootstrap_ci(scores_a, scores_b, n_resamples=10_000, alpha=0.05, seed=0)` in `evals/metrics.py`: inputs are `{query_id: score}` dicts over the same queries, queries resampled in pairs, percentile interval, returns `(mean_diff, lo, hi)`.
- `PerQueryResult.scores: dict[str, float]` (default empty), filled by `run_evaluation` with every requested metric. `rag_bench_eval` builds its result JSON field by field ([evaluator.py:35](../../../rag_bench_eval/src/rag_bench_eval/evaluator.py)), so its output is unchanged.
- Tests (§4.3): new `test_pinecone_store.py` (same kwargs with no namespace, namespace pass-through, positional `use_sparse`, `create_collection(use_sparse=False)` is cosine and the default stays dotproduct, `check_compatible` on every failure, nothing calls it); extended `test_pinecone_retriever.py`, `test_ir_runner.py`, `test_evals_metrics.py` (hand-computed bootstrap cases, identical systems give `(0, 0, 0)`, seed determinism, mismatched ids). `test_boundary.py` passes.
- CI `code-doc-rag` job now runs these five rag_core test files.

## `code_doc_rag`
- `models.py`: `SearchInput`, `Evidence`, `SearchOutput`, `DiscoverItem`, `GenerateOutput`, `AssistantResponse` per §7. `Evidence` has no builder from `SearchResult` yet (needs the score normalization; Sprint 2 `tools.py`).
- `ingest/common.py`: `seeded_permutation`, `sample_queries` (nested prefix), `sample_eval_and_tune` (head/tail), `build_pool` (relevant first, seeded distractors, errors if `pool_size` is below the relevant count or the corpus is too small), `dataset_config_hash` (canonical JSON, 16 hex chars) and `check_config_hash` (raises on mismatch, including a missing stored hash).
- Tests: `test_ingest_common.py`, `test_models.py`.

## Result
- Full `uv run pytest`: **370 passed, 0 failed** (baseline had 1 failure, fixed in Phase 0 follow-up). `ruff` clean on `packages/code_doc_rag`.

## Stage / commit
Draft message:

```
Sprint1_Phase1: rag_core additions + code_doc_rag models and sampling helpers

- rag_core (additive): get_store(namespace), PineconeRetriever(id_key),
  PineconeStore.check_compatible, paired_bootstrap_ci, PerQueryResult.scores
- code_doc_rag: §7 models, seeded sampling, pool builder, dataset config hash
- Pool now includes tune queries' relevant items; docs tune set taken from the
  permutation tail (design §5.3, §9.2 updated)
- Tests per design §4.3; CI job runs them; full suite green (370 passed)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
```

---

# Phase 2 — CosQA ingestion and descriptions (2026-12-13)

**Status: code and tests done; the full description run and the live Pinecone upsert are waiting for your go-ahead** (see "Not done yet").

## Decisions (asked and confirmed)
- Spend: smoke test first, full run only after approval.
- A relevant item whose description fails is left out of both namespaces and its queries are dropped (counted, listed in the manifest).
- Pinecone index is a new, separate one named **`code-doc-rag`** (config and design §9.1 updated from `coding-assistant`).
- Prompt v1 was tightened after the smoke test (below).

## `ingest/describe.py`
- `PROMPTS["v1"]`, `build_prompt`, `cache_key = sha256(code \0 prompt_version \0 provider:model)`.
- `DescriptionCache`: append-only JSONL, written as each result arrives (a crash loses nothing; a rerun resumes).
- `describe_all(codes, llm, ...)`: async, semaphore for concurrency (default 8, or Ollama's `concurrency`), `max_retries=3` with `backoff_s * 2**n`, per-item failure goes to `failed` and never stops the rest; empty replies count as failures. Returns descriptions, failures, cache hits, calls and token usage (for the cost line of the report).
- The prompt text is **not** part of the cache key, only its version name. So a prompt edit means a new version (`v2`), or a cache wipe if nothing is released yet (done once, below).

## `ingest/cosqa.py`
- `load_cosqa`: reads the parquet files via `hf_hub_download` into `data/hf_cache` (gitignored, fetched at run time), keeps `score == 1` qrels for `test` and `valid`; `corpus_version` = the Hugging Face revision.
- `select_cosqa` (pure): nested eval/tune samples, pool = all relevant items + seeded distractors. With the real config this gives 5,000 pool items, 200 eval and 100 tune queries.
- `describe_pool`: runs `describe_all` with the `describer` role's model.
- `build_documents` (pure): one `Document` per pool item per namespace, same ids in the same order. `code-desc` embeds the description, `code-raw` embeds the code cut to 8,191 tokens (cl100k_base, counted in `embed_truncations`); both keep the full `code` in metadata. Metadata follows §5.1 plus `dataset_config_hash` (added to design §5.1). `title` = first non-empty code line (CosQA has no titles), `uri` = `cosqa:<id>`.
- `fit_metadata`: a record over ~40 KB gets its `code` shortened, `truncated: true`, counted; the item stays.
- `upsert_namespaces`: `create_collection(use_sparse=False)` → `check_compatible` → per namespace: clear, then `add_documents(ids=doc_id)`. Clearing first means a changed `pool_size` cannot leave stale items behind; re-ingest re-embeds (cents) but makes no description calls.
- `ingest_cosqa(cfg, store, llm)`: runs everything and writes `data/ingest/cosqa_manifest.json` (surviving eval/tune queries with text and relevant ids, dropped queries, config hash) so Phase 4 scores exactly the queries whose answer is indexed. Phase 3 will add the report/CLI around it.

## Smoke test (20 pool items, gpt-4o-mini, run with the real config)
- 20/20 succeeded. Descriptions were accurate and 1-3 sentences.
- First wording: 13 of 20 began "The code ...", ignoring the prompt; a shared prefix adds noise to the embeddings. **Tightened v1** (start with a verb or the thing described; never "The code/function ...") and cleared the 20 cached entries (the key carries only the version name). Second smoke: 20/20 succeeded, none start with "The code"; usage 3,455 in / 1,148 out tokens.
- Cost projection for 5,000 items: ≈ 0.86M input + 0.29M output tokens ≈ **$0.30** at gpt-4o-mini prices.
- Reading note: a few descriptions repeat the docstring or say "takes no input parameters". Fine for MVP; not tuned further.

## Tests (no network; fakes for LLM, store, tokenizer and CosQA)
- `tests/test_describe.py` (9): prompt, cache key parts, cache persistence, rerun makes zero calls, new version/model is a miss, retry backoff 1 s then 2 s, failure skipped and not cached, empty reply, concurrency cap.
- `tests/test_cosqa.py` (23): sizes, nesting, relevant-in-pool, pool-size error, same ids in both namespaces, embedded text per namespace, §5.1 metadata, left-out item and dropped query, embed truncation (full code kept), metadata truncation (kept, flagged, counted), upsert order, incompatible index stops before any write, clearing a missing namespace, end-to-end with a rerun that makes no description calls, config hash changes with `pool_size`.
- Command: `uv run pytest` → **398 passed, 0 failed**; `ruff check` and `ruff format --check` clean on `packages/code_doc_rag`.

## Challenges and assumptions
- LangChain's Pinecone store keeps the embedded text under `text`, which counts toward the 40 KB, so `fit_metadata` measures `text` too.
- `tiktoken` and `huggingface_hub` are imported directly; both are already installed through `rag-core[openai]` and `datasets`, so no dependency was added.
- Windows console: printing characters like `⏎` raised a cp1252 error in my smoke script; use `PYTHONIOENCODING=utf-8` for ad-hoc prints.
- The smoke script loaded `.env` through `python-dotenv` (the same mechanism the app uses); I did not read or print any key.
- `snapshot_date` is the ingest date (CosQA is a static dataset).

## Not done yet (needs your go-ahead)
1. Full pool run, ≈ 5,000 items, ≈ $0.30 (descriptions only; resumable from the cache).
2. Live `ingest_cosqa`: create index `code-doc-rag` (serverless, cosine, 1536), embed ~10,000 documents (a few cents) and upsert both namespaces.
3. Acceptance check after that: `code-desc` and `code-raw` contain the same ids; a second run makes zero description calls.

## Stage / commit
Not staged or committed. Draft message once the live run is done.
