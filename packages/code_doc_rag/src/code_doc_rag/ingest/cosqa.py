"""CosQA ingestion: sample queries, build the pool, describe it, fill two namespaces.

Flow (design §5.2, §9.2):
    load -> select queries + pool (seeded) -> describe pool (cached) -> build Documents
    -> check index -> clear + upsert `code-desc` and `code-raw`

The two namespaces hold the same item ids. `code-desc` embeds the description, `code-raw` embeds
the code; both keep the full code in the `code` metadata field. An item whose description failed
is left out of **both**, so the two indexes always compare on identical pools.

The selection and document-building steps are pure functions so they can be tested without a
network; only `load_cosqa`, `describe_pool` and `upsert_namespaces` touch the outside world.
"""

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from code_doc_rag.config import CodeDataset, Config
from code_doc_rag.ingest.common import (
    build_pool,
    dataset_config_hash,
    sample_queries,
)
from code_doc_rag.ingest.describe import DescribeResult, DescriptionCache, describe_all
from code_doc_rag.ingest.namespaces import NamespaceOutcome, fill_namespace

logger = logging.getLogger(__name__)

REPO_ID = "CoIR-Retrieval/cosqa"
CORPUS_NAME = "cosqa"
EMBED_TOKEN_LIMIT = 8191  # text-embedding-3-small input limit
METADATA_LIMIT_BYTES = 40_000  # Pinecone allows ~40 KB per record; keep a little headroom


# --- loading ----------------------------------------------------------------------


@dataclass
class CosqaData:
    """The parts of CosQA this package uses.

    Attributes:
        corpus: ``corpus_id -> code``.
        queries: ``query_id -> query text``.
        qrels: ``split -> {query_id: [relevant corpus ids]}``, keeping only ``score == 1``.
        revision: Hugging Face commit of the dataset snapshot (becomes `corpus_version`).
    """

    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, list[str]]]
    revision: str


def load_cosqa(cache_dir: str | Path = "data/hf_cache") -> CosqaData:
    """Read CosQA's parquet files, downloading them into `cache_dir` the first time.

    Args:
        cache_dir: Hugging Face cache folder. Under `data/`, which is gitignored: the dataset
            is CC BY-SA and is fetched at run time, never committed.

    Returns:
        A `CosqaData` with only the ``test`` and ``valid`` qrels (the ``train`` split is unused).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def read(filename: str) -> tuple[list[dict], Path]:
        path = Path(
            hf_hub_download(REPO_ID, filename, repo_type="dataset", cache_dir=str(cache_dir))
        )
        return pq.read_table(path).to_pylist(), path

    corpus_rows, corpus_path = read("corpus/corpus-00000-of-00001.parquet")
    query_rows, _ = read("queries/queries-00000-of-00001.parquet")
    qrels: dict[str, dict[str, list[str]]] = {}
    for split in ("test", "valid"):
        rows, _ = read(f"data/{split}-00000-of-00001.parquet")
        by_query: dict[str, list[str]] = {}
        for r in rows:
            if int(r["score"]) == 1:  # a no-op for test/valid, but the rule is the contract
                by_query.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
        qrels[split] = by_query
    return CosqaData(
        corpus={str(r["_id"]): r["text"] for r in corpus_rows},
        queries={str(r["_id"]): r["text"] for r in query_rows},
        qrels=qrels,
        revision=corpus_path.parents[1].name,  # .../snapshots/<revision>/corpus/<file>
    )


# --- selection (pure) -------------------------------------------------------------


@dataclass
class Selection:
    """Which queries and which corpus items take part.

    Attributes:
        eval_queries: Sampled test-split query ids (head of the seeded permutation).
        tune_queries: Sampled valid-split query ids.
        relevant: ``query_id -> relevant corpus ids`` for eval and tune queries together.
        pool: Sorted corpus ids to index: all relevant items plus seeded distractors.
    """

    eval_queries: list[str]
    tune_queries: list[str]
    relevant: dict[str, list[str]]
    pool: list[str]


def select_cosqa(data: CosqaData, ds: CodeDataset, seed: int) -> Selection:
    """Apply the §9.2 sampling rules to `data`.

    Args:
        data: Loaded CosQA.
        ds: The ``datasets.code`` config section (sizes and split names).
        seed: ``datasets.seed``; drives every random choice here.

    Returns:
        The `Selection`. Raises ValueError (from the helpers) if a sample or the pool cannot
        be filled.
    """
    eval_q = sample_queries(data.qrels[ds.eval_split], ds.n_queries, seed)
    tune_q = sample_queries(data.qrels[ds.tune_split], ds.tune_n_queries, seed)
    relevant = {q: data.qrels[ds.eval_split][q] for q in eval_q}
    relevant.update({q: data.qrels[ds.tune_split][q] for q in tune_q})
    relevant_items = {c for cids in relevant.values() for c in cids}
    pool = build_pool(relevant_items, data.corpus.keys(), ds.pool_size, seed)
    return Selection(eval_q, tune_q, relevant, pool)


# --- descriptions -----------------------------------------------------------------


def describe_pool(
    selection: Selection, data: CosqaData, cfg: Config, llm: Any, cache_path: str | Path
) -> DescribeResult:
    """Describe every pool item with the `describer` role's model (cached).

    Args:
        selection: Output of `select_cosqa`.
        data: Loaded CosQA (for the code text).
        cfg: Validated config (prompt version and the describer's `provider:model`).
        llm: Chat model built for the `describer` role.
        cache_path: JSONL cache file (``description_gen.cache_path``).

    Returns:
        `DescribeResult`; failed items are reported there, not raised.
    """
    codes = {cid: data.corpus[cid] for cid in selection.pool}
    concurrency = cfg.resolve_llm("describer").concurrency or 8
    return asyncio.run(
        describe_all(
            codes,
            llm,
            prompt_version=cfg.description_gen.prompt_version,
            model_label=cfg.resolve_llm("describer").label(),
            cache=DescriptionCache(cache_path),
            concurrency=concurrency,
        )
    )


# --- documents (pure) -------------------------------------------------------------


class Tokenizer:
    """cl100k_base (the encoding of text-embedding-3-*), loaded on first use."""

    def __init__(self) -> None:
        self._enc: Any = None

    def _get(self) -> Any:
        if self._enc is None:
            import tiktoken

            self._enc = tiktoken.get_encoding("cl100k_base")
        return self._enc

    def encode(self, text: str) -> list[int]:
        # disallowed_special=(): code may contain strings like "<|endoftext|>" that would raise.
        return self._get().encode(text, disallowed_special=())

    def decode(self, tokens: list[int]) -> str:
        return self._get().decode(tokens)


def truncate_tokens(text: str, max_tokens: int, tokenizer: Any) -> tuple[str, bool]:
    """Cut `text` to at most `max_tokens` tokens.

    Args:
        text: Text to embed.
        max_tokens: Embedding model input limit.
        tokenizer: Object with ``encode(str) -> list`` and ``decode(list) -> str``.

    Returns:
        ``(text, was_truncated)``; the text is returned unchanged when it already fits.
    """
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_tokens:
        return text, False
    return tokenizer.decode(tokens[:max_tokens]), True


def _record_size(metadata: Mapping[str, Any], text: str) -> int:
    """Approximate stored size in bytes: LangChain keeps `text` inside the metadata too."""
    return len(json.dumps({**metadata, "text": text}, ensure_ascii=False).encode("utf-8"))


def fit_metadata(
    metadata: dict[str, Any], text: str, limit: int | None = None, shrink_field: str = "code"
) -> tuple[dict[str, Any], bool]:
    """Shrink one big field (default `code`) until the record fits Pinecone's metadata limit (§5.1).

    Args:
        metadata: Vector metadata, including a string under `shrink_field`.
        text: The embedded text, which Pinecone stores under the reserved key `text`.
        limit: Maximum record size in bytes (default `METADATA_LIMIT_BYTES`).
        shrink_field: The metadata key that is shortened (`code`, or `chunk_text` for docs).

    Returns:
        ``(metadata, truncated)``. When truncated, the copy has a shorter field and
        ``truncated: True``; the item is kept so its qrels stay valid.

    Raises:
        ValueError: If the record is too big even with that field empty.
    """
    limit = METADATA_LIMIT_BYTES if limit is None else limit
    if _record_size(metadata, text) <= limit:
        return metadata, False
    meta = {**metadata, "truncated": True}
    code = meta[shrink_field].encode("utf-8")
    while _record_size(meta, text) > limit:
        if not code:
            raise ValueError(f"record exceeds the metadata limit even without {shrink_field}")
        over = _record_size(meta, text) - limit
        code = code[: max(0, len(code) - over - 64)]  # 64 B margin for JSON escapes
        meta[shrink_field] = code.decode("utf-8", errors="ignore")
    return meta, True


@dataclass
class BuiltDocuments:
    """Everything `build_documents` produces.

    Attributes:
        ids: Item ids present in BOTH namespaces (sorted).
        code_desc: Documents for the `code-desc` namespace, in `ids` order.
        code_raw: Documents for the `code-raw` namespace, in `ids` order.
        left_out: Pool items without a description, excluded from both namespaces.
        eval_queries: Eval queries whose relevant item is indexed.
        tune_queries: Tune queries whose relevant item is indexed.
        dropped_queries: Queries removed because their relevant item was left out.
        embed_truncations: `code-raw` items cut to the embedding input limit.
        metadata_truncations: ``(code_desc, code_raw)`` counts of items flagged `truncated`.
    """

    ids: list[str]
    code_desc: list[Document]
    code_raw: list[Document]
    left_out: list[str]
    eval_queries: list[str]
    tune_queries: list[str]
    dropped_queries: list[str]
    embed_truncations: int = 0
    metadata_truncations: tuple[int, int] = (0, 0)


def build_documents(
    selection: Selection,
    data: CosqaData,
    descriptions: Mapping[str, str],
    cfg: Config,
    *,
    snapshot_date: str,
    config_hash: str,
    tokenizer: Any = None,
) -> BuiltDocuments:
    """Turn the selection and descriptions into the two namespaces' Documents.

    Args:
        selection: Output of `select_cosqa`.
        data: Loaded CosQA.
        descriptions: ``corpus_id -> description``; ids missing here are left out of both.
        cfg: Validated config (field mapping per corpus, embedding model).
        snapshot_date: ISO date recorded as `snapshot_date`.
        config_hash: Dataset config hash stored on every vector (§9.2 rule 5).
        tokenizer: Override for tests; defaults to cl100k_base.

    Returns:
        `BuiltDocuments`. Queries whose relevant item has no description are dropped, since
        they could never be answered.
    """
    tokenizer = tokenizer or Tokenizer()
    desc_cfg, raw_cfg = cfg.corpora["code_desc"], cfg.corpora["code_raw"]
    ids = [cid for cid in selection.pool if cid in descriptions]
    left_out = [cid for cid in selection.pool if cid not in descriptions]
    indexed = set(ids)

    def keep(queries: list[str]) -> list[str]:
        return [q for q in queries if all(c in indexed for c in selection.relevant[q])]

    eval_q, tune_q = keep(selection.eval_queries), keep(selection.tune_queries)
    kept = {*eval_q, *tune_q}
    dropped = [q for q in selection.eval_queries + selection.tune_queries if q not in kept]

    built = BuiltDocuments(ids, [], [], left_out, eval_q, tune_q, dropped)
    cut_desc = cut_raw = 0
    for cid in ids:
        code, description = data.corpus[cid], descriptions[cid]
        first_line = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
        base = {
            "doc_id": cid,
            "source": "code",
            "corpus": CORPUS_NAME,
            "corpus_version": data.revision,
            "snapshot_date": snapshot_date,
            "embedding_model": cfg.embedding.model,
            "title": first_line[:100],
            "uri": f"{CORPUS_NAME}:{cid}",
            "truncated": False,
            "dataset_config_hash": config_hash,
        }
        values = {"code": code, "description": description}

        for corpus, docs in ((desc_cfg, built.code_desc), (raw_cfg, built.code_raw)):
            text = values[corpus.embed_field]
            if corpus is raw_cfg:  # only raw text can exceed the embedding input limit
                text, was_cut = truncate_tokens(text, EMBED_TOKEN_LIMIT, tokenizer)
                built.embed_truncations += was_cut
            meta = {**base, **{f: values[f] for f in corpus.payload_fields}}
            meta, cut = fit_metadata(meta, text)
            if corpus is raw_cfg:
                cut_raw += cut
            else:
                cut_desc += cut
            docs.append(Document(page_content=text, metadata=meta))
    built.metadata_truncations = (cut_desc, cut_raw)
    return built


# --- upsert -----------------------------------------------------------------------


def upsert_namespaces(
    store: Any, cfg: Config, built: BuiltDocuments, config_hash: str, *, force: bool = False
) -> list[NamespaceOutcome]:
    """Create/validate the index, then make both namespaces hold `built` (skipping current ones).

    Args:
        store: A `rag_core` `PineconeStore` already pointed at the configured index name.
        cfg: Validated config (namespaces, embedding model, metric).
        built: Output of `build_documents`.
        config_hash: Current dataset config hash; a namespace stored under another hash is rebuilt.
        force: Rebuild both namespaces even if they look current.

    Returns:
        One `NamespaceOutcome` per namespace (``skipped`` or ``rebuilt``).

    Side effects:
        Creates the index if absent (cosine, `use_sparse=False`). A rebuilt namespace is emptied
        first, so a changed `pool_size` cannot leave old items behind, then upserted with
        ``ids=doc_id`` (idempotent). Embeds the documents of rebuilt namespaces via OpenAI.

    Raises:
        ValueError: From `check_compatible` if the index dimension or metric is wrong.
    """
    store.create_collection(use_sparse=False)
    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)
    outcomes = []
    for corpus_key, docs in (("code_desc", built.code_desc), ("code_raw", built.code_raw)):
        namespace = cfg.corpora[corpus_key].namespace
        vector_store = store.get_store(namespace=namespace)
        outcomes.append(fill_namespace(vector_store, namespace, docs, config_hash, force=force))
    return outcomes


# --- orchestration ----------------------------------------------------------------


@dataclass
class CosqaIngestResult:
    """What `ingest_cosqa` reports; Phase 3 folds this into the ingestion report (§5.4)."""

    config_hash: str
    pool_size: int
    indexed: int
    left_out: list[str]
    dropped_queries: list[str]
    embed_truncations: int
    metadata_truncations: tuple[int, int]
    description_calls: int
    description_cache_hits: int
    description_input_tokens: int
    description_output_tokens: int
    namespaces: list[NamespaceOutcome]
    manifest_path: str = ""


def ingest_cosqa(
    cfg: Config,
    store: Any,
    llm: Any,
    *,
    cache_dir: str | Path = "data/hf_cache",
    manifest_path: str | Path = "data/ingest/cosqa_manifest.json",
    force: bool = False,
    today: Callable[[], str] = lambda: date.today().isoformat(),
) -> CosqaIngestResult:
    """Run the whole CosQA ingestion for `cfg`.

    Args:
        cfg: Validated config.
        store: `rag_core` `PineconeStore` for the configured index.
        llm: Chat model for the `describer` role.
        cache_dir: Hugging Face cache folder.
        force: Rebuild both namespaces even if they already hold this run's documents.
        manifest_path: Where the final query lists and qrels are written, so `eval retrieval`
            scores exactly the queries whose relevant item is indexed.
        today: Date source (injected for tests).

    Returns:
        A `CosqaIngestResult`.

    Side effects:
        Description API calls (cache misses only), embedding API calls, Pinecone writes and
        the manifest file.
    """
    ds = cfg.datasets
    config_hash = dataset_config_hash(ds.model_dump(mode="json"))
    data = load_cosqa(cache_dir)
    selection = select_cosqa(data, ds.code, ds.seed)
    described = describe_pool(selection, data, cfg, llm, cfg.description_gen.cache_path)
    built = build_documents(
        selection,
        data,
        described.descriptions,
        cfg,
        snapshot_date=today(),
        config_hash=config_hash,
    )
    store.set_collection(cfg.vector_store.index)
    outcomes = upsert_namespaces(store, cfg, built, config_hash, force=force)
    _write_manifest(manifest_path, data, selection, built, config_hash)
    return CosqaIngestResult(
        config_hash=config_hash,
        pool_size=len(selection.pool),
        indexed=len(built.ids),
        left_out=built.left_out,
        dropped_queries=built.dropped_queries,
        embed_truncations=built.embed_truncations,
        metadata_truncations=built.metadata_truncations,
        description_calls=described.calls,
        description_cache_hits=described.cache_hits,
        description_input_tokens=described.input_tokens,
        description_output_tokens=described.output_tokens,
        namespaces=outcomes,
        manifest_path=str(manifest_path),
    )


def _write_manifest(
    path: str | Path,
    data: CosqaData,
    selection: Selection,
    built: BuiltDocuments,
    config_hash: str,
) -> None:
    """Write the surviving eval/tune queries with their text and relevant ids as JSON."""

    def entries(qids: list[str]) -> list[dict[str, Any]]:
        return [
            {"query_id": q, "text": data.queries[q], "relevant": selection.relevant[q]}
            for q in qids
        ]

    manifest = {
        "dataset_config_hash": config_hash,
        "corpus_version": data.revision,
        "eval": entries(built.eval_queries),
        "tune": entries(built.tune_queries),
        "dropped_queries": built.dropped_queries,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
