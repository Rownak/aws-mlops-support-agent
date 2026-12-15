"""Filling one Pinecone namespace idempotently (design §5.4, §9.2 rule 5).

Shared by the CosQA and FreshStack ingests. A namespace is skipped when it already holds
exactly what this run would write, so re-running ingest costs no embeddings; `force` rebuilds it.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

FETCH_BATCH = 100  # ids per fetch call; keeps the request URL short


@dataclass
class NamespaceOutcome:
    """What happened to one namespace in this run.

    Attributes:
        namespace: Pinecone namespace name.
        status: ``"skipped"`` (already current) or ``"rebuilt"`` (cleared and upserted).
        count: Number of documents the namespace should hold.
        content_hash: `namespace_hash` of those documents, for the ingestion report.
    """

    namespace: str
    status: str
    count: int
    content_hash: str


def namespace_hash(docs: Sequence[Document]) -> str:
    """Hash of a namespace's content: ids plus the embedded text of each, order-independent.

    Returns:
        First 16 hex chars of a sha256, like `dataset_config_hash`.
    """
    parts = sorted(
        f"{d.metadata['doc_id']}\x00{hashlib.sha256(d.page_content.encode('utf-8')).hexdigest()}"
        for d in docs
    )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def namespace_is_current(
    vector_store: Any, namespace: str, ids: Sequence[str], config_hash: str
) -> bool:
    """True if every expected id is stored and carries the current dataset config hash.

    Fetches the ids in batches and stops at the first missing id or stale hash. A namespace
    that is empty, partly written or built from another config therefore reads as not current.

    Args:
        vector_store: LangChain `PineconeVectorStore` (its public `index` is used to fetch).
        namespace: Namespace to inspect.
        ids: Ids this run would write.
        config_hash: Current `dataset_config_hash`.
    """
    for start in range(0, len(ids), FETCH_BATCH):
        batch = list(ids[start : start + FETCH_BATCH])
        try:
            found = vector_store.index.fetch(ids=batch, namespace=namespace).vectors
        except Exception:  # noqa: BLE001 - a namespace that doesn't exist yet just isn't current
            return False
        for doc_id in batch:
            vec = found.get(doc_id)
            if vec is None or (vec.metadata or {}).get("dataset_config_hash") != config_hash:
                return False
    return True


def fill_namespace(
    vector_store: Any,
    namespace: str,
    docs: Sequence[Document],
    config_hash: str,
    *,
    force: bool = False,
) -> NamespaceOutcome:
    """Make `namespace` hold exactly `docs`, doing nothing if it already does.

    Args:
        vector_store: `PineconeVectorStore` bound to `namespace`.
        namespace: Namespace name (for the outcome and the fetch).
        docs: Documents to store; ``metadata["doc_id"]`` is the vector id.
        config_hash: Current `dataset_config_hash`.
        force: Rebuild even if the namespace looks current.

    Returns:
        A `NamespaceOutcome`.

    Side effects:
        When rebuilding: deletes everything in the namespace, then embeds and upserts `docs`.
    """
    ids = [d.metadata["doc_id"] for d in docs]
    outcome = NamespaceOutcome(namespace, "skipped", len(docs), namespace_hash(docs))
    if not force and namespace_is_current(vector_store, namespace, ids, config_hash):
        return outcome
    clear_namespace(vector_store)
    vector_store.add_documents(list(docs), ids=ids)
    outcome.status = "rebuilt"
    return outcome


def clear_namespace(vector_store: Any) -> None:
    """Delete everything in the store's namespace; a namespace that doesn't exist yet is fine."""
    try:
        vector_store.delete(delete_all=True)
    except Exception as e:  # noqa: BLE001 - Pinecone raises a 404 for a never-used namespace
        if "not found" not in str(e).lower() and "404" not in str(e):
            raise
