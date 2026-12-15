# Sprint 2 — Retrieval Tools and Discover Mode

Sprint 2 of 4 · Estimate ≈ 4 h (+ ≈ 45 min if fusion is built) · Reference: `design.md` §3, §6.1–6.2, §7, §8, §9.1, §11

## Goal

Decide how code is retrieved (description index, raw index, or a fusion of both), then turn the indexed corpora into retrieval tools and a working discover mode, with per-source thresholds set on the tuning splits.

**Runnable end state**
- `code-doc-rag eval overlap` shows where `code-desc` and `code-raw` fail on the tune split, and the decision on fusion is recorded.
- `code-doc-rag discover "<query>"` returns ranked results with IDs, links and one-line summaries; `--show-raw` shows the `code-raw` results next to the active code corpus.
- `code-doc-rag eval retrieval` still reproduces the Sprint 1 table (within 0.02) and adds the strong-match rate per source.

## Dependencies

- Sprint 1: three populated namespaces, `Evidence` models, config and LLM factory, `eval retrieval` and `eval compare`.
- Sprint 1 results to build on (200 CosQA test queries, pool 5,000): `code-desc` vs. `code-raw` nDCG@10 0.470 vs. 0.506, diff −0.036, CI [−0.081, +0.010]. A tie at this sample size, so the choice of route is open.
- Still open from Sprint 1: the `code-desc` / `code-raw` same-ids check (Phase 1 of this sprint can run it as part of the overlap work).
- Needs `OPENAI_API_KEY` and `PINECONE_API_KEY`. No new dependency is planned; Phase 2 reuses the tiktoken tokenizer already used by ingest and asks before adding anything.

## Phase 0 — Retrieval route decision: overlap analysis (≈ 40 min; + ≈ 45 min if fusion is built)

Question: do `code-desc` and `code-raw` fail on different queries? If they do, fusing them (reciprocal rank fusion, RRF) can beat either one. All analysis and tuning use the **tune split** (100 CosQA valid queries); the eval split is touched only once, at the end.

- [ ] Run the missing Sprint 1 check: `code-desc` and `code-raw` hold the same ids (fetch the pool ids from both namespaces and compare)
- [ ] Add `eval overlap` (logic in `eval_retrieval.py`): evaluate both namespaces on the tune split and count, at k=5 and k=10, queries where **both hit**, **only desc hits**, **only raw hits**, **both miss** (hit = a relevant item in the top k)
- [ ] Report the "either hits" rate (the ceiling for any fusion) next to the best single route; write `overlap.json` and `overlap.md` under `eval/results/<timestamp>/`
- [ ] List up to 10 queries each for "only desc hits", "only raw hits" and "both miss" (query text, relevant id, rank of the relevant item in each route)
- [ ] Read ~20 of the listed failures and label each: label noise (a reasonable result marked wrong), vocabulary mismatch, or ambiguous query; write the counts and two or three examples in the execution log
- [ ] **Decision gate** (rule fixed before running): build fusion only if "either hits" at k=10 is at least 5 points above the best single route. Otherwise record "no fusion" and stop here
- [ ] Record the decision in the execution log and `design.md` §14 (fusion is no longer deferred, or is confirmed as not worth it); set `code_active` in the config accordingly, keeping the Sprint 1 table as the reference
- [ ] Unit tests for the overlap counts (hand-built per-query hits) and for the same-ids check

Only if the gate says go:

- [ ] `fusion.py`: `rrf(rankings, c=60)` merges ranked `doc_id` lists from the two namespaces; both share ids, so no mapping is needed; ties break by `doc_id` so results are deterministic
- [ ] Tune `c` (try 20 and 60) on the tune split only; then run the eval split once and compare fused vs. the best single route with the paired bootstrap 95% CI (`eval compare` tolerance applies to reruns)
- [ ] Add a `code-fused` row to the results table; the query is embedded once and sent to both namespaces
- [ ] Unit tests: RRF on hand-computed rankings, a doc present in only one list, deterministic tie-breaking

## Phase 1 — Plan schema and retrieval tools (≈ 45 min)

- [ ] `plan.py`: `Plan` model (design §6.1) plus the two fixed rules applied after planning: `generate` always includes `code`; an empty `sources` becomes `["code", "docs"]`. The planner call itself is Sprint 3
- [ ] Check what `similarity_search_with_relevance_scores` returns for this cosine index and map it to the normalized [0, 1] `Evidence.score` (design §7: `(raw + 1) / 2`); test the mapping with known values
- [ ] `tools.py`: `search_code(SearchInput)` and `search_docs(SearchInput)` as thin wrappers over `PineconeRetriever(id_key="doc_id")`; `search_code` uses the namespace named by `code_active`; `k` comes from `corpora.<name>.k`
- [ ] Build `Evidence` from each result as in the design §5.1 table: `code-desc` (text = `code` metadata, description = embedded text), `code-raw` (text = `code`), `docs` (text = `chunk_text`); copy `title`, `uri`, `truncated`
- [ ] If a source cannot be reached (Pinecone or network error), return an empty `SearchOutput` with a `warning` string instead of raising; add `warning: str | None = None` to `SearchOutput`
- [ ] Unit tests with a fake store: Evidence mapping per corpus, score normalization, `k`, and the unavailable-source warning

## Phase 2 — Context assembly, sufficiency and threshold tuning (≈ 1 h)

- [ ] `context.py`: remove duplicates by `doc_id`; keep each source's results separate (never merge by raw score); assign `S1..Sn` with code first, then docs
- [ ] Per-source token budget (`context_budget_tokens`): reuse the tiktoken tokenizer from `ingest/cosqa.py`; drop whole lowest-ranked items until the source fits; keep at least one item. If this would need a new dependency, ask first
- [ ] `sufficiency.py`: per source `strong` if the top score is at least that source's threshold (wrap `rag_core`'s `assess_confidence`); return the per-source flags
- [ ] `code-doc-rag tune`: for `code_desc`, `code_raw` and `docs`, run the **tune split** only, record each query's top-1 score and whether top-1 is relevant, and print the threshold that maximizes F1 of "top-1 is relevant", with the precision and recall it gives (thresholds are per variant because score distributions differ, design §9.1)
- [ ] The command prints the values and does not edit the YAML; write them into the config by hand with a comment (tune split, n, date). Thresholds are not part of `dataset_config_hash`, so no re-ingest is needed
- [ ] Guard: `tune` refuses to run if any tune query id is also an eval query id (the Sprint 1 disjoint check, re-asserted in code)
- [ ] Unit tests: dedupe and ID order, budget trimming, strong/weak at the threshold, threshold search on synthetic scores, the tune/eval disjoint guard

## Phase 3 — Discover mode and CLI (≈ 1 h)

- [ ] `responders/discover.py`: build `DiscoverItem`s from the assembled `Evidence`. `ref`, `doc_id`, `source`, `uri` and `low_confidence` come from metadata and the sufficiency flags; the summaries are the only LLM output (`summarizer` role, one structured call that returns `{ref, summary}` per item)
- [ ] Reject a summarizer reply that names an unknown `ref` or misses one; on failure fall back to the description or first code line as the summary and add a warning
- [ ] Outcome rules from design §6.2: all strong, ranked results; some weak, weak ones labeled "low confidence"; all weak, "No strong matches" plus the best weak matches, labeled
- [ ] `code-doc-rag discover "<query>" [--source code|docs|both] [--k N] [--show-raw] [--json]`: no planner yet, so the CLI builds a fixed `Plan(mode="discover", rationale="cli")`; `both` is the default; `--show-raw` prints the `code-raw` results for the same query beside the active code corpus; `--json` prints `AssistantResponse`
- [ ] CosQA items have no URL, so code results show `doc_id` instead of a link; the `truncated` flag is shown when set
- [ ] One source failing prints its warning and still shows the other source's results (exit code 0)
- [ ] Unit tests with fake tools and a fake summarizer: the three outcome cases, summary-only LLM use (all other fields equal the metadata), bad summarizer reply, one failing source

## Phase 4 — Day-1 results and demo (≈ 30 min)

- [ ] Re-run `eval retrieval` and compare with the Sprint 1 results using `eval compare` (tolerance 0.02): the tools and thresholds must not change the numbers
- [ ] Extend `eval retrieval` with the strong-match rate and the precision of "strong" per source on the eval split, using the thresholds from config; add them to `results.md` and `results.json`
- [ ] `eval/datasets/demo_day1.txt`: three code queries and one docs query, chosen **before** looking at results; `code-doc-rag demo-day1` runs each through discover (code: `code-desc` and `code-raw` side by side) and prints the output
- [ ] Write the Day-1 results table (retrieval metrics, CIs, the Phase 0 overlap numbers, strong rates) in the execution log, with the reduced-pool note and the seed
- [ ] Update `design.md` (§11, §14, §16) for the Phase 0 decision and the tuned thresholds; update the execution log with test commands and results

## Deliverables

- Overlap analysis, its decision, and (only if the gate passes) `fusion.py` with a `code-fused` row in the results table
- `plan.py` (schema and rules), `tools.py`, `context.py`, `sufficiency.py`, `responders/discover.py`
- Commands: `eval overlap`, `tune`, `discover`, `demo-day1`
- Per-source thresholds recorded in `configs/code_doc_rag.yaml`
- Day-1 results table and the execution log

## Acceptance criteria

- [ ] `code-desc` and `code-raw` contain the same ids (checked directly, not assumed)
- [ ] The overlap analysis uses the tune split only; the fusion decision and its rule are written down before the numbers are read
- [ ] If fusion is built: `c` is chosen on the tune split, the eval split is run once, and the fused result is reported with a paired bootstrap CI whichever way it goes
- [ ] Discover output matches stored metadata (ids, uri, source); the LLM writes only the summaries (unit-tested)
- [ ] Thresholds come from the tune split only, are set in config, and `tune` refuses overlapping tune and eval ids
- [ ] One unavailable source produces a warning, not a crash, and the other source's results are still returned
- [ ] `eval retrieval` numbers agree with Sprint 1 within 0.02 (`eval compare`)
- [ ] `uv run pytest` shows no failures and ruff is clean; every phase has tests under `packages/code_doc_rag/tests/`

## Deferred (not in this sprint)

- Planner call and `ask` command (Sprint 3); generate mode, validator, abstention (Sprint 3 and later)
- Hybrid BM25 + dense, query rewriting, weighted fusion, learned fusion, reranker tuning
- Caching query embeddings (would make eval reruns bit-identical; the 0.02 tolerance covers it for now)
- Larger pools, local-model runs, MCP adapter

## If behind (cut in this order)

1. Skip the fusion build even if the gate passes; record the overlap result and leave RRF for later
2. Drop `--json` and `--show-raw` from `discover` (keep the `demo-day1` side-by-side)
3. Report strong-match rate only, without precision of "strong"
