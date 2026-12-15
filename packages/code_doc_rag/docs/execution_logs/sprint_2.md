# Sprint 2 — Execution log

## Phase 0 — Retrieval route decision (done)

**Implemented**
- `eval_retrieval.py`: `namespace_ids`, `check_same_ids`, `relevant_ranks`, `overlap_counts`, `fusion_gate`, `list_examples`, `run_overlap` (tune split only), plus `search_both`, `score_rankings`, `run_fusion`.
- `fusion.py`: `rrf(rankings, c=60)` (ties break by `doc_id`) and `PrecomputedRetriever` (reuses `run_evaluation`/bootstrap, so `c` can be tried without re-searching).
- CLI: `eval overlap`, `eval fusion`. Tests: `test_eval_retrieval.py` (overlap, gate, same-ids), `test_fusion.py`.

**Results** (seed 42; overlap on 100 tune queries; fusion on 200 eval queries)
- Same ids: `code-desc` and `code-raw` both hold 5,000 ids (checked directly).
- Gate (fixed before running): build fusion if either-hits@10 >= best single + 0.05.

| k | both | only desc | only raw | neither | desc | raw | either |
|---|---|---|---|---|---|---|---|
| 5 | 47 | 11 | 10 | 32 | 0.58 | 0.57 | 0.68 |
| 10 | 65 | 11 | 10 | 14 | 0.76 | 0.75 | 0.86 |

  Gain +0.10 -> **build fusion**.
- Failure labels (20 read: 10 neither, 5 only-desc, 5 only-raw): vocabulary mismatch 11, label noise 6, ambiguous 3. Noise e.g. "delete empty elements in list" -> `unique(seq)`; "calculate an average" -> `variance(arr)`. Mismatch e.g. "how do i clear python cache" -> `purge_cache`. Ambiguous e.g. "how to modify print function".
- Fusion (depth 20 per route, query embedded once): tune nDCG@10 c=20: 0.5058, c=60: 0.5061 -> **c=60**. Eval (once):

| System | recall@5 | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|---|
| code-desc | 0.600 | 0.740 | 0.384 | 0.469 |
| code-raw | 0.645 | 0.745 | 0.435 | 0.510 |
| code-fused | 0.665 | 0.790 | 0.434 | 0.520 |

  Fused − desc nDCG@10 +0.051 [+0.020, +0.082]; fused − raw +0.010 [−0.022, +0.042] (tie), recall@10 +0.045 [0.000, +0.090].
- Decision: fusion is no longer deferred (design §14). `code_active` stays `code_desc` (user choice); `code-fused` not yet wired into `search_code`.

**Assumptions / limits**
- Fusion depth 20 per route and `c` in {20, 60} are my choices. `code-fused` lives in `fusion.json/md`, not `results.json`, so `eval compare` against Sprint 1 is unaffected.
- Tune queries whose relevant item was dropped at ingest are skipped.
- Fusion run is a single eval-split run; its numbers are not re-run-stable to better than ~0.02 (query embeddings vary).

**Commands**
```
uv run code-doc-rag eval overlap
uv run code-doc-rag eval fusion
uv run pytest packages/code_doc_rag -q   # 96 passed
uv run ruff check packages/code_doc_rag  # clean
```
