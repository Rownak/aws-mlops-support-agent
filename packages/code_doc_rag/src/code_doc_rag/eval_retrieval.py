"""Retrieval evaluation: ``code-desc`` vs. ``code-raw`` and ``docs`` (design §11, sprint 1 phase 4).

Fits into the architecture as the first measurement on top of the ingested namespaces. It reuses
`rag_core`'s `run_evaluation` and `paired_bootstrap_ci`; nothing here calls an LLM, only the
embedding model (one call per query). The query sets are rebuilt from the cached datasets with
the same seed as ingest, so ingest and eval always agree on which queries and relevant items exist.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rag_core.evals.ir_runner import RunResult, run_evaluation
from rag_core.evals.metrics import paired_bootstrap_ci
from rag_core.retriever.pinecone import PineconeRetriever

from code_doc_rag.config import Config
from code_doc_rag.ingest.common import dataset_config_hash
from code_doc_rag.ingest.cosqa import load_cosqa, select_cosqa
from code_doc_rag.ingest.freshstack import load_freshstack, select_docs
from code_doc_rag.ingest.namespaces import namespace_is_current

TOLERANCE = 0.02  # max run-to-run change accepted; one query flipping moves recall by 0.005
CODE_METRICS = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
DOCS_METRICS = ["recall@5", "recall@10", "ndcg@10"]
NOTE = (
    "Pools are reduced (CosQA pool and FreshStack docs-only corpus), and the doc relevance "
    "labels are our adaptation (union over nuggets, binary), not the benchmark's own."
)


def check_namespace_current(
    vector_store: Any, namespace: str, ids: list[str], config_hash: str
) -> None:
    """Refuse to evaluate a namespace that is missing items or was built from another config.

    Args:
        vector_store: LangChain `PineconeVectorStore` for the namespace.
        namespace: Namespace name (used in the message).
        ids: Items the eval queries need (their relevant ids).
        config_hash: Current `dataset_config_hash`.

    Raises:
        ValueError: If any id is absent or carries a different config hash.
    """
    if not namespace_is_current(vector_store, namespace, ids, config_hash):
        raise ValueError(
            f"namespace {namespace!r} is missing items or was built with a different dataset "
            f"config (current hash {config_hash}). Re-run `code-doc-rag ingest`."
        )


def evaluate_namespace(
    vector_store: Any,
    texts: dict[str, str],
    relevant: dict[str, list[str]],
    metrics: list[str],
    label: str,
    dataset: str,
) -> RunResult:
    """Search every query in one namespace and score it against binary relevance labels.

    Args:
        vector_store: Store bound to the namespace.
        texts: ``query_id -> query text`` (order kept).
        relevant: ``query_id -> relevant item ids``.
        metrics: Keys of `rag_core`'s metric registry.
        label: Experiment name, e.g. ``"code-desc"``.
        dataset: Dataset name for the result.

    Returns:
        The `RunResult` (mean `metrics` and per-query `scores`).
    """
    queries = {q: SimpleNamespace(text=t) for q, t in texts.items()}
    qrels = {q: dict.fromkeys(relevant[q], 1) for q in texts}
    retriever = PineconeRetriever(vector_store, id_key="doc_id")
    return run_evaluation(retriever, queries, qrels, label, {}, dataset, metrics)


def compare(a: RunResult, b: RunResult, metrics: list[str], seed: int) -> dict[str, dict]:
    """Paired bootstrap 95% CI on ``a - b`` for every metric (same queries in both runs).

    Returns:
        ``metric -> {"mean_diff", "ci_low", "ci_high"}``. A CI containing 0 means a tie.
    """
    out = {}
    for m in metrics:
        sa = {r.query_id: r.scores[m] for r in a.per_query}
        sb = {r.query_id: r.scores[m] for r in b.per_query}
        mean, lo, hi = paired_bootstrap_ci(sa, sb, seed=seed)
        out[m] = {"mean_diff": mean, "ci_low": lo, "ci_high": hi}
    return out


def _flatten(x: Any, prefix: str = "") -> dict[str, float]:
    """Every number in a nested dict, keyed by its path (``code/difference/mrr@10/ci_low``)."""
    if isinstance(x, dict):
        return {k: v for key, val in x.items() for k, v in _flatten(val, f"{prefix}/{key}").items()}
    return {prefix: x} if isinstance(x, float) else {}


def compare_results(a: dict, b: dict, tolerance: float = TOLERANCE) -> list[str]:
    """List the numbers that differ by more than `tolerance` between two results files.

    Args:
        a: Parsed ``results.json`` of the first run.
        b: Parsed ``results.json`` of the second run.
        tolerance: Largest accepted absolute change per number (default 0.02).

    Returns:
        One line per violating number (empty when the runs agree). Numbers present in only one
        file count as violations.
    """
    fa, fb = _flatten(a), _flatten(b)
    bad = [
        f"{k}: {fa[k]:.4f} vs {fb[k]:.4f}"
        for k in fa.keys() & fb.keys()
        if abs(fa[k] - fb[k]) > tolerance
    ]
    bad += [f"{k}: only in one file" for k in fa.keys() ^ fb.keys()]
    return sorted(bad)


def render_markdown(result: dict[str, Any]) -> str:
    """The results as Markdown tables with the sample sizes, seed and model mapping (§11)."""
    lines = [
        "# Retrieval results",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Index: `{result['index']}` ({result['embedding_model']}); seed {result['seed']}",
        f"- Dataset config hash: `{result['dataset_config_hash']}`",
        f"- Role models: {result['role_models']}",
        f"- Note: {result['note']}",
    ]
    code, docs = result["code"], result["docs"]
    cols = list(next(iter(code["systems"].values())))
    lines += [
        "",
        f"## Code (CosQA): n_queries={code['n_queries']}, pool_size={code['pool_size']}",
        "",
        "| System | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, scores in code["systems"].items():
        lines.append(f"| {name} | " + " | ".join(f"{scores[c]:.3f}" for c in cols) + " |")
    lines += ["", "`code-desc` minus `code-raw`, paired bootstrap 95% CI:", ""]
    lines += ["| Metric | Diff | 95% CI |", "|---|---|---|"]
    for m, d in code["difference"].items():
        lines.append(f"| {m} | {d['mean_diff']:+.3f} | [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
    dcols = list(docs["metrics"])
    lines += [
        "",
        f"## Docs (FreshStack LangChain): n_queries={docs['n_queries']}, "
        f"pool_size={docs['pool_size']}",
        "",
        "| System | " + " | ".join(dcols) + " |",
        "|---|" + "---|" * len(dcols),
        "| docs | " + " | ".join(f"{docs['metrics'][c]:.3f}" for c in dcols) + " |",
    ]
    return "\n".join(lines) + "\n"


def run_retrieval(
    cfg: Config,
    store: Any,
    *,
    cache_dir: str | Path = "data/hf_cache",
    out_dir: str | Path = "packages/code_doc_rag/eval/results",
    now: datetime | None = None,
) -> Path:
    """Evaluate all three namespaces and write ``results.json`` and ``results.md``.

    Args:
        cfg: Validated config (namespaces, seed, role-to-model mapping).
        store: `PineconeStore` whose index is already set.
        cache_dir: Hugging Face cache folder (datasets are read from it; no download if present).
        out_dir: Parent of the timestamped results folder.
        now: Timestamp override for tests.

    Returns:
        The results folder, ``<out_dir>/<timestamp>``.

    Raises:
        ValueError: If a namespace is stale (see `check_namespace_current`).
    """
    ds = cfg.datasets
    config_hash = dataset_config_hash(ds.model_dump(mode="json"))
    ns = {k: c.namespace for k, c in cfg.corpora.items()}
    stores = {k: store.get_store(namespace=name) for k, name in ns.items()}

    cosqa = load_cosqa(cache_dir)
    csel = select_cosqa(cosqa, ds.code, ds.seed)
    ctexts = {q: cosqa.queries[q] for q in csel.eval_queries}
    fresh = load_freshstack(cache_dir)
    dsel = select_docs(fresh, ds.docs, ds.seed)
    dtexts = {q: fresh.queries[q]["text"] for q in dsel.eval_queries}

    # Check every namespace before the first search, so a stale one fails fast.
    for key, sel in (("code_desc", csel), ("code_raw", csel), ("docs", dsel)):
        needed = sorted({c for q in sel.eval_queries for c in sel.relevant[q]})
        check_namespace_current(stores[key], ns[key], needed, config_hash)

    runs = {
        key: evaluate_namespace(stores[key], ctexts, csel.relevant, CODE_METRICS, ns[key], "cosqa")
        for key in ("code_desc", "code_raw")
    }
    docs_run = evaluate_namespace(
        stores["docs"], dtexts, dsel.relevant, DOCS_METRICS, ns["docs"], "freshstack-langchain"
    )

    stamp = now or datetime.now(UTC)
    result = {
        "generated_at": stamp.isoformat(timespec="seconds"),
        "index": cfg.vector_store.index,
        "embedding_model": cfg.embedding.model,
        "seed": ds.seed,
        "dataset_config_hash": config_hash,
        "role_models": cfg.role_models(),
        "note": NOTE,
        "code": {
            "n_queries": len(ctexts),
            "pool_size": len(csel.pool),
            "systems": {ns[k]: r.metrics for k, r in runs.items()},
            "difference": compare(runs["code_desc"], runs["code_raw"], CODE_METRICS, ds.seed),
        },
        "docs": {
            "n_queries": len(dtexts),
            "pool_size": len(dsel.corpus),
            "metrics": docs_run.metrics,
        },
    }
    folder = Path(out_dir) / stamp.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (folder / "results.md").write_text(render_markdown(result), encoding="utf-8")
    return folder


# --- Sprint 2 phase 0: do code-desc and code-raw fail on different queries? -------------------

OVERLAP_KS = (5, 10)
FUSION_GATE_POINTS = (
    0.05  # fixed before running: build fusion only if either-hits@10 beats best by this
)
LIST_LIMIT = 10  # queries listed per bucket


def namespace_ids(vector_store: Any, namespace: str) -> set[str]:
    """Every vector id stored in a namespace (Pinecone serverless ``index.list`` pages)."""
    return {i for page in vector_store.index.list(namespace=namespace) for i in page}


def check_same_ids(ids_a: set[str], ids_b: set[str]) -> dict[str, int]:
    """Assert two namespaces hold the same ids (the Sprint 1 check left open).

    Returns:
        ``{"count": n}`` when equal.

    Raises:
        ValueError: Naming how many ids each side has that the other lacks.
    """
    if ids_a != ids_b:
        raise ValueError(
            f"namespaces differ: {len(ids_a - ids_b)} ids only in the first, "
            f"{len(ids_b - ids_a)} only in the second"
        )
    return {"count": len(ids_a)}


def relevant_ranks(run: RunResult, relevant: dict[str, list[str]]) -> dict[str, int | None]:
    """1-based rank of the best relevant item in each query's top 10, or None if absent."""
    out: dict[str, int | None] = {}
    for r in run.per_query:
        rel = set(relevant[r.query_id])
        out[r.query_id] = next((i + 1 for i, d in enumerate(r.retrieved) if d in rel), None)
    return out


def overlap_counts(
    desc: dict[str, int | None], raw: dict[str, int | None], k: int
) -> dict[str, float | int]:
    """Split queries by which route hits (a relevant item within the top `k`).

    Args:
        desc: ``query_id -> rank`` for `code-desc` (None = no relevant item in the top 10).
        raw: Same for `code-raw`.
        k: Cut-off.

    Returns:
        Counts ``both``, ``only_desc``, ``only_raw``, ``neither`` plus rates ``desc``, ``raw``,
        ``best_single`` and ``either`` (the ceiling for any fusion).
    """

    def hit(rank: int | None) -> bool:
        return rank is not None and rank <= k

    both = only_desc = only_raw = neither = 0
    for q in desc:
        d, r = hit(desc[q]), hit(raw[q])
        both += d and r
        only_desc += d and not r
        only_raw += r and not d
        neither += not d and not r
    n = len(desc)
    rate = {
        "desc": (both + only_desc) / n,
        "raw": (both + only_raw) / n,
        "either": (n - neither) / n,
    }
    return {
        "n": n,
        "both": both,
        "only_desc": only_desc,
        "only_raw": only_raw,
        "neither": neither,
        **rate,
        "best_single": max(rate["desc"], rate["raw"]),
    }


def fusion_gate(counts_k10: dict[str, Any]) -> dict[str, Any]:
    """Apply the decision rule: go if either-hits@10 >= best single route + 5 points."""
    gain = round(counts_k10["either"] - counts_k10["best_single"], 9)  # no float edge at 0.05
    return {
        "gain": gain,
        "threshold": FUSION_GATE_POINTS,
        "build_fusion": gain >= FUSION_GATE_POINTS,
    }


def list_examples(
    texts: dict[str, str],
    relevant: dict[str, list[str]],
    desc: dict[str, int | None],
    raw: dict[str, int | None],
    k: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Up to `LIST_LIMIT` queries per bucket (only_desc, only_raw, neither) at cut-off `k`."""

    def hit(rank: int | None) -> bool:
        return rank is not None and rank <= k

    buckets: dict[str, list[dict[str, Any]]] = {"only_desc": [], "only_raw": [], "neither": []}
    for q in desc:
        d, r = hit(desc[q]), hit(raw[q])
        name = (
            "only_desc"
            if d and not r
            else "only_raw"
            if r and not d
            else "neither"
            if not d
            else None
        )
        if name and len(buckets[name]) < LIST_LIMIT:
            buckets[name].append(
                {
                    "query_id": q,
                    "query": texts[q],
                    "relevant_id": relevant[q][0],
                    "rank_desc": desc[q],
                    "rank_raw": raw[q],
                }
            )
    return buckets


def render_overlap_markdown(res: dict[str, Any]) -> str:
    """The overlap tables, gate decision and example lists as Markdown."""
    lines = [
        "# Overlap: code-desc vs. code-raw (tune split)",
        "",
        f"- Generated: {res['generated_at']}; seed {res['seed']}; n_queries={res['n_queries']}",
        f"- Same ids in both namespaces: {res['same_ids']['count']}",
        "",
        "| k | both | only desc | only raw | neither | desc | raw | either (ceiling) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, c in res["counts"].items():
        lines.append(
            f"| {k} | {c['both']} | {c['only_desc']} | {c['only_raw']} | {c['neither']} | "
            f"{c['desc']:.3f} | {c['raw']:.3f} | {c['either']:.3f} |"
        )
    g = res["gate"]
    lines += [
        "",
        f"Gate (k=10): either minus best single = {g['gain']:+.3f}, needs >= {g['threshold']:.2f} "
        f"-> **{'build fusion' if g['build_fusion'] else 'no fusion'}**",
    ]
    for name, rows in res["examples"].items():
        lines += ["", f"## {name} (k=10, up to {LIST_LIMIT})", ""]
        lines += [
            "| query_id | query | relevant id | rank desc | rank raw |",
            "|---|---|---|---|---|",
        ]
        for e in rows:
            q = e["query"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {e['query_id']} | {q} | {e['relevant_id']} | "
                f"{e['rank_desc']} | {e['rank_raw']} |"
            )
    return "\n".join(lines) + "\n"


def run_overlap(
    cfg: Config,
    store: Any,
    *,
    cache_dir: str | Path = "data/hf_cache",
    out_dir: str | Path = "packages/code_doc_rag/eval/results",
    now: datetime | None = None,
) -> Path:
    """Run the same-ids check and the overlap analysis on the **tune split** only.

    Args:
        cfg: Validated config.
        store: `PineconeStore` whose index is already set.
        cache_dir: Hugging Face cache folder.
        out_dir: Parent of the timestamped results folder.
        now: Timestamp override for tests.

    Returns:
        The folder holding ``overlap.json`` and ``overlap.md``.

    Raises:
        ValueError: If the two namespaces hold different ids.
    """
    ds = cfg.datasets
    ns = {k: c.namespace for k, c in cfg.corpora.items()}
    stores = {k: store.get_store(namespace=ns[k]) for k in ("code_desc", "code_raw")}
    ids = {k: namespace_ids(stores[k], ns[k]) for k in stores}
    same = check_same_ids(ids["code_desc"], ids["code_raw"])

    cosqa = load_cosqa(cache_dir)
    csel = select_cosqa(cosqa, ds.code, ds.seed)
    # Queries whose relevant item was dropped at ingest cannot be scored; skip them.
    tune = [q for q in csel.tune_queries if set(csel.relevant[q]) & ids["code_desc"]]
    texts = {q: cosqa.queries[q] for q in tune}
    ranks = {}
    for key in stores:
        run = evaluate_namespace(stores[key], texts, csel.relevant, ["recall@10"], ns[key], "cosqa")
        ranks[key] = relevant_ranks(run, csel.relevant)
    counts = {
        f"k={k}": overlap_counts(ranks["code_desc"], ranks["code_raw"], k) for k in OVERLAP_KS
    }
    stamp = now or datetime.now(UTC)
    res = {
        "generated_at": stamp.isoformat(timespec="seconds"),
        "seed": ds.seed,
        "split": "tune",
        "n_queries": len(tune),
        "same_ids": same,
        "counts": counts,
        "gate": fusion_gate(counts["k=10"]),
        "examples": list_examples(texts, csel.relevant, ranks["code_desc"], ranks["code_raw"]),
    }
    folder = Path(out_dir) / stamp.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "overlap.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (folder / "overlap.md").write_text(render_overlap_markdown(res), encoding="utf-8")
    return folder


# --- Sprint 2 phase 0: fusion (built because the gate passed) ---------------------------------

FUSION_DEPTH = 20  # candidates taken from each namespace before fusing
FUSION_CS = (20, 60)


def search_both(stores: dict[str, Any], names: dict[str, str], texts: dict[str, str]):
    """Embed each query once and search both code namespaces with the same vector.

    Returns:
        ``{"code_desc": {query text: ids}, "code_raw": {...}}``, each ranked, `FUSION_DEPTH` long.
    """
    embed = stores["code_desc"].embeddings
    out: dict[str, dict[str, list[str]]] = {k: {} for k in stores}
    for text in texts.values():
        vector = embed.embed_query(text)
        for key, vs in stores.items():
            res = vs.index.query(
                vector=vector, top_k=FUSION_DEPTH, namespace=names[key], include_metadata=True
            )
            out[key][text] = [m.metadata["doc_id"] for m in res.matches]
    return out


def score_rankings(
    rankings: dict[str, list[str]],
    texts: dict[str, str],
    relevant: dict[str, list[str]],
    label: str,
) -> RunResult:
    """Score stored rankings with the standard code metrics."""
    from code_doc_rag.fusion import PrecomputedRetriever

    queries = {q: SimpleNamespace(text=t) for q, t in texts.items()}
    qrels = {q: dict.fromkeys(relevant[q], 1) for q in texts}
    return run_evaluation(
        PrecomputedRetriever(rankings), queries, qrels, label, {}, "cosqa", CODE_METRICS
    )


def run_fusion(
    cfg: Config,
    store: Any,
    *,
    cache_dir: str | Path = "data/hf_cache",
    out_dir: str | Path = "packages/code_doc_rag/eval/results",
    now: datetime | None = None,
) -> Path:
    """Choose RRF `c` on the tune split, then run the eval split once and compare.

    Writes ``fusion.json`` and ``fusion.md`` with a ``code-fused`` row next to the two single
    routes and paired bootstrap CIs of fused minus each route.
    """
    from code_doc_rag.fusion import rrf

    ds = cfg.datasets
    ns = {k: cfg.corpora[k].namespace for k in ("code_desc", "code_raw")}
    stores = {k: store.get_store(namespace=ns[k]) for k in ns}
    cosqa = load_cosqa(cache_dir)
    csel = select_cosqa(cosqa, ds.code, ds.seed)
    ids = namespace_ids(stores["code_desc"], ns["code_desc"])
    check_same_ids(ids, namespace_ids(stores["code_raw"], ns["code_raw"]))

    def prepare(query_ids: list[str]):
        qs = [q for q in query_ids if set(csel.relevant[q]) & ids]
        texts = {q: cosqa.queries[q] for q in qs}
        return texts, search_both(stores, ns, texts)

    def fused(texts: dict[str, str], both: dict, c: int) -> dict[str, list[str]]:
        return {t: rrf([both["code_desc"][t], both["code_raw"][t]], c) for t in texts.values()}

    tune_texts, tune_both = prepare(csel.tune_queries)
    tune_ndcg = {
        c: score_rankings(fused(tune_texts, tune_both, c), tune_texts, csel.relevant, "f").metrics[
            "ndcg@10"
        ]
        for c in FUSION_CS
    }
    best_c = max(FUSION_CS, key=lambda c: (tune_ndcg[c], c))  # tie -> larger c

    texts, both = prepare(csel.eval_queries)  # the one and only eval-split run
    runs = {
        "code-desc": score_rankings(both["code_desc"], texts, csel.relevant, "code-desc"),
        "code-raw": score_rankings(both["code_raw"], texts, csel.relevant, "code-raw"),
        "code-fused": score_rankings(fused(texts, both, best_c), texts, csel.relevant, "fused"),
    }
    stamp = now or datetime.now(UTC)
    res = {
        "generated_at": stamp.isoformat(timespec="seconds"),
        "seed": ds.seed,
        "depth": FUSION_DEPTH,
        "tune_ndcg@10_by_c": {str(c): v for c, v in tune_ndcg.items()},
        "chosen_c": best_c,
        "n_queries": len(texts),
        "systems": {k: r.metrics for k, r in runs.items()},
        "fused_minus": {
            other: compare(runs["code-fused"], runs[other], CODE_METRICS, ds.seed)
            for other in ("code-desc", "code-raw")
        },
    }
    cols = list(next(iter(res["systems"].values())))
    lines = [
        "# Fusion (RRF) on the eval split",
        "",
        f"- seed {res['seed']}; depth {FUSION_DEPTH} per route; n_queries={res['n_queries']}",
        f"- Tune nDCG@10 by c: {res['tune_ndcg@10_by_c']} -> chosen c={best_c}",
        "",
        "| System | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    lines += [
        f"| {k} | " + " | ".join(f"{v[c]:.3f}" for c in cols) + " |"
        for k, v in res["systems"].items()
    ]
    for other, diffs in res["fused_minus"].items():
        lines += ["", f"`code-fused` minus `{other}`, paired bootstrap 95% CI:", ""]
        lines += ["| Metric | Diff | 95% CI |", "|---|---|---|"]
        lines += [
            f"| {m} | {d['mean_diff']:+.3f} | [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |"
            for m, d in diffs.items()
        ]
    folder = Path(out_dir) / stamp.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fusion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (folder / "fusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder
