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
