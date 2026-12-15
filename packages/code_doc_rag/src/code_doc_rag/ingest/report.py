"""The ingestion report (design §5.4): what a run indexed, skipped, truncated and spent.

`build_report` returns plain JSON-ready data, so it is easy to test; `write_report` saves it as
JSON (for programs) and Markdown (for people).
"""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from code_doc_rag.config import Config
from code_doc_rag.ingest.cosqa import CosqaIngestResult
from code_doc_rag.ingest.freshstack import DocsIngestResult

# USD per million (input, output) tokens, for the cost line only. Unknown model -> no estimate.
CHAT_PRICES = {"openai:gpt-4o-mini": (0.15, 0.60)}


def description_cost_usd(model_label: str, tokens_in: int, tokens_out: int) -> float | None:
    """Estimated cost of this run's description calls, or None if the model's price is unknown."""
    price = CHAT_PRICES.get(model_label)
    if price is None:
        return None
    return round(tokens_in / 1e6 * price[0] + tokens_out / 1e6 * price[1], 4)


def build_report(
    cfg: Config,
    code: CosqaIngestResult | None,
    docs: DocsIngestResult | None,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Collect everything §5.4 asks for into one dict.

    Args:
        cfg: Validated config (index, embedding model, role-to-model mapping).
        code: Result of the CosQA ingest, or None if it was not run.
        docs: Result of the FreshStack ingest, or None if it was not run.
        now: Timestamp override for tests.

    Returns:
        Dict with ``code`` and ``docs`` sections (None when not run). The description cost covers
        only the calls made in this run, so a cached rerun shows zero.
    """
    report: dict[str, Any] = {
        "generated_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "index": cfg.vector_store.index,
        "embedding_model": cfg.embedding.model,
        "role_models": cfg.role_models(),
        "code": None,
        "docs": None,
    }
    if code is not None:
        label = cfg.resolve_llm("describer").label()
        report["code"] = {
            "dataset_config_hash": code.config_hash,
            "pool_size": code.pool_size,
            "indexed": code.indexed,
            "left_out_items": code.left_out,
            "dropped_queries": code.dropped_queries,
            "embed_truncations": code.embed_truncations,
            "metadata_truncations": {
                "code-desc": code.metadata_truncations[0],
                "code-raw": code.metadata_truncations[1],
            },
            "descriptions": {
                "model": label,
                "calls": code.description_calls,
                "cache_hits": code.description_cache_hits,
                "input_tokens": code.description_input_tokens,
                "output_tokens": code.description_output_tokens,
                "estimated_usd": description_cost_usd(
                    label, code.description_input_tokens, code.description_output_tokens
                ),
            },
            "namespaces": [asdict(n) for n in code.namespaces],
            "manifest": code.manifest_path,
        }
    if docs is not None:
        report["docs"] = {
            "dataset_config_hash": docs.config_hash,
            "docs_chunks": docs.n_doc_chunks,
            "indexed": docs.indexed,
            "eval_queries": docs.eval_queries,
            "tune_queries": docs.tune_queries,
            "dropped_queries": docs.dropped_queries,
            "embed_truncations": docs.embed_truncations,
            "metadata_truncations": docs.metadata_truncations,
            "embed_tokens": docs.embed_tokens,
            "estimated_embedding_usd": round(docs.estimated_usd, 4),
            "namespaces": [asdict(docs.namespace)],
            "manifest": docs.manifest_path,
        }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """A short human-readable version of `build_report`'s output."""
    lines = [
        "# Ingestion report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Index: `{report['index']}` ({report['embedding_model']})",
        f"- Role models: {report['role_models']}",
    ]
    if report["code"]:
        c = report["code"]
        d = c["descriptions"]
        lines += [
            "",
            "## Code (CosQA)",
            f"- Dataset config hash: `{c['dataset_config_hash']}`",
            f"- Pool: {c['indexed']} indexed of {c['pool_size']}; "
            f"left out (no description): {len(c['left_out_items'])}",
            f"- Dropped queries: {len(c['dropped_queries'])}",
            f"- Truncations: embedding input {c['embed_truncations']}, metadata "
            f"{c['metadata_truncations']}",
            f"- Descriptions ({d['model']}): {d['calls']} calls, {d['cache_hits']} cache hits, "
            f"{d['input_tokens']} in / {d['output_tokens']} out tokens, "
            f"est. ${d['estimated_usd']}",
        ]
        lines += _namespace_lines(c["namespaces"])
    if report["docs"]:
        s = report["docs"]
        lines += [
            "",
            "## Docs (FreshStack LangChain)",
            f"- Dataset config hash: `{s['dataset_config_hash']}`",
            f"- Chunks: {s['indexed']} indexed (docs-only: {s['docs_chunks']})",
            f"- Queries: {s['eval_queries']} eval, {s['tune_queries']} tune; "
            f"dropped (no relevant docs chunk): {len(s['dropped_queries'])}",
            f"- Truncations: embedding input {s['embed_truncations']}, metadata "
            f"{s['metadata_truncations']}",
            f"- Embedding: ~{s['embed_tokens']:,} tokens, est. ${s['estimated_embedding_usd']}",
        ]
        lines += _namespace_lines(s["namespaces"])
    return "\n".join(lines) + "\n"


def _namespace_lines(namespaces: list[dict[str, Any]]) -> list[str]:
    return [
        f"- Namespace `{n['namespace']}`: {n['status']}, {n['count']} docs, "
        f"hash `{n['content_hash']}`"
        for n in namespaces
    ]


def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``ingestion_report.json`` and ``ingestion_report.md`` into `out_dir`.

    Returns:
        The two paths. Creates `out_dir` if needed. A section this run did not produce
        (``--only code`` or ``--only docs``) is carried over from the previous report, so the
        report always describes both corpora once both have been ingested.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "ingestion_report.json", out / "ingestion_report.md"
    if json_path.exists():
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        for section in ("code", "docs"):
            if report[section] is None:
                report[section] = previous.get(section)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
