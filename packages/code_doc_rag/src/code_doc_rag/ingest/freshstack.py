"""FreshStack (LangChain) ingestion: docs-only corpus, sampled queries, `docs` namespace.

Flow (design §5.3, §9.2):
    load -> keep documentation chunks -> label queries (union over nuggets) -> drop queries
    with no relevant doc chunk -> sample eval (head) and tune (tail) -> cost check
    -> fill the `docs` namespace

Chunks are used as FreshStack provides them: re-chunking would break the relevance labels.
Selection and document building are pure; only `load_freshstack` and `ingest_freshstack`
touch the outside world.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from code_doc_rag.config import Config, DocsDataset
from code_doc_rag.ingest.common import build_pool, dataset_config_hash, sample_eval_and_tune
from code_doc_rag.ingest.cosqa import EMBED_TOKEN_LIMIT, Tokenizer, fit_metadata, truncate_tokens
from code_doc_rag.ingest.namespaces import NamespaceOutcome, fill_namespace

logger = logging.getLogger(__name__)

CORPUS_REPO = "freshstack/corpus-oct-2024"
QUERIES_REPO = "freshstack/queries-oct-2024"
SUBSET = "langchain"
CORPUS_NAME = "freshstack-langchain"
SNAPSHOT_DATE = "2024-10"  # the dataset is a fixed October-2024 snapshot of the repos
DOC_EXTENSIONS = (".md", ".mdx", ".rst", ".ipynb")  # confirmed docs rule (Phase 1 review)
MIN_CHUNK_CHARS = 20
USD_PER_M_EMBED_TOKENS = 0.02  # text-embedding-3-small; used only for the printed estimate


# --- loading ----------------------------------------------------------------------


@dataclass
class FreshstackData:
    """The parts of FreshStack this package uses.

    Attributes:
        chunks: ``chunk_id -> {"text", "url"}`` for the whole LangChain corpus.
        queries: ``query_id -> {"text", "relevant"}``; ``relevant`` is the union over nuggets
            of ``relevant_corpus_ids`` (binary labels, `non_relevant_corpus_ids` is not used).
        revision: Hugging Face revision of the corpus snapshot (becomes `corpus_version`).
    """

    chunks: dict[str, dict[str, str]]
    queries: dict[str, dict[str, Any]]
    revision: str


def load_freshstack(cache_dir: str | Path = "data/hf_cache") -> FreshstackData:
    """Read the LangChain subset of FreshStack, downloading it into `cache_dir` on first use.

    Args:
        cache_dir: Hugging Face cache folder, under the gitignored `data/` (CC BY-SA data is
            fetched at run time, never committed).

    Returns:
        A `FreshstackData`.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def fetch(repo: str, filename: str) -> Path:
        return Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(cache_dir)))

    corpus_path = fetch(CORPUS_REPO, f"{SUBSET}/train-00000-of-00001.parquet")
    queries_path = fetch(QUERIES_REPO, f"{SUBSET}/test-00000-of-00001.parquet")
    chunks = {
        r["_id"]: {"text": r["text"], "url": (r["metadata"] or {}).get("url", "")}
        for r in pq.read_table(corpus_path).to_pylist()
    }
    queries: dict[str, dict[str, Any]] = {}
    for r in pq.read_table(queries_path).to_pylist():
        relevant = {c for n in r["nuggets"] for c in n["relevant_corpus_ids"]}
        # FreshStack queries are StackOverflow questions: title + body is the search text.
        queries[r["query_id"]] = {
            "text": f"{r['query_title']}\n\n{r['query_text']}".strip(),
            "relevant": relevant,
        }
    return FreshstackData(chunks, queries, corpus_path.parents[1].name)


# --- selection (pure) -------------------------------------------------------------


def is_doc_chunk(url: str, text: str) -> bool:
    """The docs-only rule: a documentation file extension and at least `MIN_CHUNK_CHARS` chars."""
    return url.lower().endswith(DOC_EXTENSIONS) and len(text) >= MIN_CHUNK_CHARS


@dataclass
class DocsSelection:
    """Which docs chunks and queries take part.

    Attributes:
        corpus: Sorted ids of the doc chunks to index.
        eval_queries: Eval query ids (head of the seeded permutation).
        tune_queries: Tune query ids (tail, disjoint from eval).
        relevant: ``query_id -> sorted relevant doc-chunk ids`` for eval and tune queries.
        dropped_queries: Queries with no relevant doc chunk left after the docs-only filter.
        n_doc_chunks: Doc chunks before any `max_corpus_chunks` cap.
    """

    corpus: list[str]
    eval_queries: list[str]
    tune_queries: list[str]
    relevant: dict[str, list[str]]
    dropped_queries: list[str]
    n_doc_chunks: int


def select_docs(data: FreshstackData, ds: DocsDataset, seed: int) -> DocsSelection:
    """Apply the §5.3 and §9.2 rules to `data`.

    Args:
        data: Loaded FreshStack.
        ds: The ``datasets.docs`` config section.
        seed: ``datasets.seed``.

    Returns:
        The `DocsSelection`. If `max_corpus_chunks` is set the corpus is capped like the code
        pool: all relevant chunks of the sampled queries are kept, the rest are seeded distractors.
    """
    doc_ids = {cid for cid, c in data.chunks.items() if is_doc_chunk(c["url"], c["text"])}
    usable = {
        q: sorted(info["relevant"] & doc_ids)
        for q, info in data.queries.items()
        if info["relevant"] & doc_ids
    }
    dropped = sorted(set(data.queries) - set(usable))
    eval_q, tune_q = sample_eval_and_tune(usable, ds.n_queries, ds.tune_n_queries, seed)
    relevant = {q: usable[q] for q in eval_q + tune_q}
    corpus = sorted(doc_ids)
    if ds.max_corpus_chunks is not None:
        needed = {c for cids in relevant.values() for c in cids}
        corpus = build_pool(needed, doc_ids, ds.max_corpus_chunks, seed)
    return DocsSelection(corpus, eval_q, tune_q, relevant, dropped, len(doc_ids))


# --- documents (pure) -------------------------------------------------------------


@dataclass
class BuiltDocs:
    """Documents for the `docs` namespace plus counters for the report.

    Attributes:
        docs: One `Document` per chunk, in `selection.corpus` order.
        embed_truncations: Chunks cut to the embedding input limit.
        metadata_truncations: Chunks whose `chunk_text` metadata was shortened (`truncated`).
        embed_tokens: Total tokens that will be embedded (after truncation).
    """

    docs: list[Document]
    embed_truncations: int
    metadata_truncations: int
    embed_tokens: int

    @property
    def estimated_usd(self) -> float:
        """Rough embedding cost at `USD_PER_M_EMBED_TOKENS`."""
        return self.embed_tokens / 1e6 * USD_PER_M_EMBED_TOKENS


def build_docs_documents(
    selection: DocsSelection,
    data: FreshstackData,
    cfg: Config,
    *,
    config_hash: str,
    tokenizer: Any = None,
) -> BuiltDocs:
    """Turn the selected chunks into `Document`s with the §5.1 metadata.

    Args:
        selection: Output of `select_docs`.
        data: Loaded FreshStack.
        cfg: Validated config (the `docs` corpus mapping, embedding model).
        config_hash: Dataset config hash stored on every vector.
        tokenizer: Override for tests; defaults to cl100k_base.

    Returns:
        `BuiltDocs`. `page_content` is the chunk (cut to the embedding input limit if needed);
        `chunk_text` metadata holds the chunk too (full, unless the record is over the size limit).
    """
    tokenizer = tokenizer or Tokenizer()
    corpus_cfg = cfg.corpora["docs"]
    docs: list[Document] = []
    embed_cuts = meta_cuts = tokens = 0
    for cid in selection.corpus:
        chunk = data.chunks[cid]
        text, cut = truncate_tokens(chunk["text"], EMBED_TOKEN_LIMIT, tokenizer)
        embed_cuts += cut
        tokens += min(len(tokenizer.encode(text)), EMBED_TOKEN_LIMIT)
        values = {
            "chunk_text": chunk["text"],
            "title": chunk["url"].rsplit("/", 1)[-1],
            "uri": chunk["url"],
        }
        meta = {
            "doc_id": cid,
            "source": "docs",
            "corpus": CORPUS_NAME,
            "corpus_version": data.revision,
            "snapshot_date": SNAPSHOT_DATE,
            "embedding_model": cfg.embedding.model,
            "truncated": False,
            "dataset_config_hash": config_hash,
            **{f: values[f] for f in corpus_cfg.payload_fields},
        }
        meta, shrunk = fit_metadata(meta, text, shrink_field="chunk_text")
        meta_cuts += shrunk
        docs.append(Document(page_content=text, metadata=meta))
    return BuiltDocs(docs, embed_cuts, meta_cuts, tokens)


# --- orchestration ----------------------------------------------------------------


@dataclass
class DocsIngestResult:
    """What `ingest_freshstack` reports; folded into the ingestion report (§5.4)."""

    config_hash: str
    n_doc_chunks: int
    indexed: int
    eval_queries: int
    tune_queries: int
    dropped_queries: list[str]
    embed_truncations: int
    metadata_truncations: int
    embed_tokens: int
    estimated_usd: float
    namespace: NamespaceOutcome
    manifest_path: str


def ingest_freshstack(
    cfg: Config,
    store: Any,
    *,
    cache_dir: str | Path = "data/hf_cache",
    manifest_path: str | Path = "data/ingest/freshstack_manifest.json",
    force: bool = False,
    max_embed_tokens: int | None = None,
    log: Callable[[str], None] = print,
) -> DocsIngestResult:
    """Run the whole FreshStack docs ingestion for `cfg`.

    Args:
        cfg: Validated config.
        store: `rag_core` `PineconeStore` already pointed at the configured index.
        cache_dir: Hugging Face cache folder.
        manifest_path: Where the final query lists and relevance labels are written.
        force: Rebuild the namespace even if it already holds these documents.
        max_embed_tokens: Abort before embedding if the estimate is above this (None = no limit).
        log: Receives the cost-check line (`print` by default).

    Returns:
        A `DocsIngestResult`.

    Raises:
        ValueError: If the estimate exceeds `max_embed_tokens`, or the index is incompatible.

    Side effects:
        Prints the chunk count and estimated tokens/cost **before** any embedding call. Unless the
        namespace is current, clears and refills it (OpenAI embedding calls, Pinecone writes).
        Writes the manifest file.
    """
    ds = cfg.datasets
    config_hash = dataset_config_hash(ds.model_dump(mode="json"))
    data = load_freshstack(cache_dir)
    selection = select_docs(data, ds.docs, ds.seed)
    built = build_docs_documents(selection, data, cfg, config_hash=config_hash)
    log(
        f"FreshStack docs: {len(built.docs)} chunks, ~{built.embed_tokens:,} embedding tokens "
        f"(~${built.estimated_usd:.2f}); {len(selection.dropped_queries)} queries dropped "
        "(no relevant docs chunk)"
    )
    if max_embed_tokens is not None and built.embed_tokens > max_embed_tokens:
        raise ValueError(
            f"estimated {built.embed_tokens:,} embedding tokens exceeds "
            f"--max-embed-tokens {max_embed_tokens:,}"
        )

    store.set_collection(cfg.vector_store.index)
    store.create_collection(use_sparse=False)
    store.check_compatible(cfg.embedding.model, cfg.embedding.metric)
    namespace = cfg.corpora["docs"].namespace
    outcome = fill_namespace(
        store.get_store(namespace=namespace), namespace, built.docs, config_hash, force=force
    )
    _write_manifest(manifest_path, data, selection, config_hash)
    return DocsIngestResult(
        config_hash=config_hash,
        n_doc_chunks=selection.n_doc_chunks,
        indexed=len(built.docs),
        eval_queries=len(selection.eval_queries),
        tune_queries=len(selection.tune_queries),
        dropped_queries=selection.dropped_queries,
        embed_truncations=built.embed_truncations,
        metadata_truncations=built.metadata_truncations,
        embed_tokens=built.embed_tokens,
        estimated_usd=built.estimated_usd,
        namespace=outcome,
        manifest_path=str(manifest_path),
    )


def _write_manifest(
    path: str | Path, data: FreshstackData, selection: DocsSelection, config_hash: str
) -> None:
    """Write the eval/tune queries with their text and relevant chunk ids as JSON."""

    def entries(qids: list[str]) -> list[dict[str, Any]]:
        return [
            {"query_id": q, "text": data.queries[q]["text"], "relevant": selection.relevant[q]}
            for q in qids
        ]

    manifest: Mapping[str, Any] = {
        "dataset_config_hash": config_hash,
        "corpus_version": data.revision,
        "eval": entries(selection.eval_queries),
        "tune": entries(selection.tune_queries),
        "dropped_queries": selection.dropped_queries,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
