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
