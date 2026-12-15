"""Command-line entry point: ``code-doc-rag ingest`` (design §5, sprint 1 phase 3).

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
    from rag_core.embeddings.factory import get_embedding
    from rag_core.llm.factory import get_llm
    from rag_core.vectorstores.pinecone_store import PineconeStore

    role = cfg.resolve_llm("describer")
    llm = get_llm(role.factory_config(), **role.factory_kwargs())
    embedding = get_embedding(
        {
            "provider": cfg.embedding.provider,
            "model": cfg.embedding.model,
            "api_key": os.environ[cfg.llm.providers.openai.api_key_env],
        }
    )
    store = PineconeStore({"api_key": os.environ["PINECONE_API_KEY"]}, embedding)
    store.set_collection(cfg.vector_store.index)
    return llm, store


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


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``code-doc-rag`` script."""
    args = build_parser().parse_args(argv)
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    try:
        cfg = load_config(args.config)
        preflight(cfg, dict(os.environ))
        llm, store = make_clients(cfg)
        run_ingest(args, cfg, llm, store)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
