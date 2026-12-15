"""Command-line entry point: ``code-doc-rag ingest`` and ``eval retrieval`` (design §5, §11).

Exit codes: 0 success, 2 for a configuration or environment problem (missing key, wrong index
dimension/metric, estimate over the cost limit). Those are reported as one line, before any
description or embedding call is made.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from code_doc_rag.config import Config, load_config

DEFAULT_CONFIG = "packages/code_doc_rag/configs/code_doc_rag.yaml"
DEFAULT_OUT_DIR = "data/ingest"
DEFAULT_RESULTS_DIR = "packages/code_doc_rag/eval/results"  # gitignored


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (a function so tests can call it)."""
    parser = argparse.ArgumentParser(prog="code-doc-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="Describe, embed and upsert the CosQA and docs corpora.")
    ing.add_argument("--config", default=DEFAULT_CONFIG, help="Path to code_doc_rag.yaml.")
    ing.add_argument("--only", choices=["code", "docs"], help="Ingest just one corpus.")
    ing.add_argument(
        "--force", action="store_true", help="Rebuild namespaces even if they are already current."
    )
    ing.add_argument(
        "--max-embed-tokens",
        type=int,
        default=None,
        help="Abort the docs ingest if the embedding estimate is above this.",
    )
    ing.add_argument("--cache-dir", default="data/hf_cache", help="Hugging Face cache folder.")
    ing.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Manifests and report folder.")
    ev = sub.add_parser("eval", help="Run an evaluation.")
    ev_sub = ev.add_subparsers(dest="eval_command", required=True)
    ret = ev_sub.add_parser("retrieval", help="Code (desc vs. raw) and docs retrieval metrics.")
    ret.add_argument("--config", default=DEFAULT_CONFIG, help="Path to code_doc_rag.yaml.")
    ret.add_argument("--cache-dir", default="data/hf_cache", help="Hugging Face cache folder.")
    ret.add_argument("--out-dir", default=DEFAULT_RESULTS_DIR, help="Results parent folder.")
    ovl = ev_sub.add_parser("overlap", help="Where code-desc and code-raw fail (tune split).")
    ovl.add_argument("--config", default=DEFAULT_CONFIG, help="Path to code_doc_rag.yaml.")
    ovl.add_argument("--cache-dir", default="data/hf_cache", help="Hugging Face cache folder.")
    ovl.add_argument("--out-dir", default=DEFAULT_RESULTS_DIR, help="Results parent folder.")
    fus = ev_sub.add_parser("fusion", help="RRF of code-desc and code-raw (tune c, eval once).")
    fus.add_argument("--config", default=DEFAULT_CONFIG, help="Path to code_doc_rag.yaml.")
    fus.add_argument("--cache-dir", default="data/hf_cache", help="Hugging Face cache folder.")
    fus.add_argument("--out-dir", default=DEFAULT_RESULTS_DIR, help="Results parent folder.")
    cmp = ev_sub.add_parser(
        "compare", help="Check two results.json files agree within a tolerance."
    )
    cmp.add_argument("first")
    cmp.add_argument("second")
    cmp.add_argument(
        "--tolerance", type=float, default=0.02, help="Max absolute change per number."
    )
    return parser


def preflight(cfg: Config, env: dict[str, str]) -> None:
    """Fail early, before any API spend, if a required secret is missing.

    Raises:
        RuntimeError: Naming the missing environment variable (never printing a value).
    """
    needed = [cfg.llm.providers.openai.api_key_env, "PINECONE_API_KEY"]
    missing = [name for name in needed if not env.get(name)]
    if missing:
        raise RuntimeError(f"missing environment variable(s): {', '.join(missing)}")


def make_clients(cfg: Config) -> tuple[Any, Any]:
    """Build the describer LLM and the Pinecone store from the config and environment.

    Returns:
        ``(llm, store)``; the store's index name is already set.
    """
    from rag_core.llm.factory import get_llm

    role = cfg.resolve_llm("describer")
    llm = get_llm(role.factory_config(), **role.factory_kwargs())
    return llm, make_store(cfg)


def make_store(cfg: Config) -> Any:
    """Build the Pinecone store (embedding model + index name) without any chat model.

    Returns:
        A `PineconeStore` whose index name is already set. Used by `eval`, which needs no LLM.
    """
    from rag_core.embeddings.factory import get_embedding
    from rag_core.vectorstores.pinecone_store import PineconeStore

    embedding = get_embedding(
        {
            "provider": cfg.embedding.provider,
            "model": cfg.embedding.model,
            "api_key": os.environ[cfg.llm.providers.openai.api_key_env],
        }
    )
    store = PineconeStore({"api_key": os.environ["PINECONE_API_KEY"]}, embedding)
    store.set_collection(cfg.vector_store.index)
    return store


def run_ingest(args: argparse.Namespace, cfg: Config, llm: Any, store: Any) -> None:
    """Preflight the index, run the chosen corpora, write the report.

    Args:
        args: Parsed `ingest` arguments.
        cfg: Validated config.
        llm: Describer chat model.
        store: `PineconeStore` for the configured index.

    Raises:
        ValueError: From `check_compatible` or the token limit.
    """
    from code_doc_rag.ingest.cosqa import ingest_cosqa
    from code_doc_rag.ingest.freshstack import ingest_freshstack
    from code_doc_rag.ingest.report import build_report, write_report

    # Cheap checks first: a wrong index must stop the run before descriptions are paid for.
    store.create_collection(use_sparse=False)
    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)

    out = Path(args.out_dir)
    code = docs = None
    if args.only in (None, "code"):
        code = ingest_cosqa(
            cfg,
            store,
            llm,
            cache_dir=args.cache_dir,
            manifest_path=out / "cosqa_manifest.json",
            force=args.force,
        )
    if args.only in (None, "docs"):
        docs = ingest_freshstack(
            cfg,
            store,
            cache_dir=args.cache_dir,
            manifest_path=out / "freshstack_manifest.json",
            force=args.force,
            max_embed_tokens=args.max_embed_tokens,
        )
    json_path, md_path = write_report(build_report(cfg, code, docs), out)
    print(f"Report: {md_path} (and {json_path.name})")


def run_eval_retrieval(args: argparse.Namespace, cfg: Config, store: Any) -> None:
    """Check the index, run the retrieval eval and print where the results went.

    Raises:
        ValueError: From `check_compatible` or a stale namespace.
    """
    from code_doc_rag.eval_retrieval import run_retrieval

    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)
    folder = run_retrieval(cfg, store, cache_dir=args.cache_dir, out_dir=args.out_dir)
    print(f"Results: {folder / 'results.md'} (and results.json)")


def run_eval_overlap(args: argparse.Namespace, cfg: Config, store: Any) -> None:
    """Run the same-ids check and overlap analysis (tune split) and print where it went."""
    from code_doc_rag.eval_retrieval import run_overlap

    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)
    folder = run_overlap(cfg, store, cache_dir=args.cache_dir, out_dir=args.out_dir)
    print(f"Overlap: {folder / 'overlap.md'} (and overlap.json)")


def run_eval_fusion(args: argparse.Namespace, cfg: Config, store: Any) -> None:
    """Run the fusion eval (c tuned on the tune split, eval split run once) and print the path."""
    from code_doc_rag.eval_retrieval import run_fusion

    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)
    folder = run_fusion(cfg, store, cache_dir=args.cache_dir, out_dir=args.out_dir)
    print(f"Fusion: {folder / 'fusion.md'} (and fusion.json)")


def run_eval_compare(args: argparse.Namespace) -> int:
    """Compare two ``results.json`` files; needs no config, keys or network.

    Returns:
        Exit code: 0 if every number agrees within the tolerance, 1 otherwise.
    """
    import json

    from code_doc_rag.eval_retrieval import compare_results

    first, second = (
        json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.first, args.second)
    )
    bad = compare_results(first, second, args.tolerance)
    for line in bad:
        print(line)
    print(f"{'DIFFER' if bad else 'OK'}: {len(bad)} number(s) beyond +/-{args.tolerance}")
    return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``code-doc-rag`` script."""
    args = build_parser().parse_args(argv)
    if args.command == "eval" and args.eval_command == "compare":
        raise SystemExit(run_eval_compare(args))
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    try:
        cfg = load_config(args.config)
        preflight(cfg, dict(os.environ))
        if args.command == "ingest":
            llm, store = make_clients(cfg)
            run_ingest(args, cfg, llm, store)
        elif args.eval_command == "retrieval":
            run_eval_retrieval(args, cfg, make_store(cfg))
        elif args.eval_command == "fusion":
            run_eval_fusion(args, cfg, make_store(cfg))
        elif args.eval_command == "overlap":
            run_eval_overlap(args, cfg, make_store(cfg))
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
