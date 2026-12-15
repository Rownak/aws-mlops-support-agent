"""Reciprocal rank fusion of the ``code-desc`` and ``code-raw`` rankings (sprint 2 phase 0).

Both namespaces share doc ids, so fusing needs no id mapping. Only ranks are used, never raw
scores, because the two score distributions differ (design §9.1).
"""

from collections.abc import Sequence
from types import SimpleNamespace


def rrf(rankings: Sequence[Sequence[str]], c: int = 60) -> list[str]:
    """Merge ranked ``doc_id`` lists: ``score(d) = sum over lists of 1 / (c + rank)``, rank from 1.

    Args:
        rankings: Ranked id lists, best first. A doc missing from a list gets no term from it.
        c: Damping constant; larger values flatten the gap between top ranks.

    Returns:
        Ids by descending fused score; ties break by ``doc_id`` so the order is deterministic.
    """
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (c + rank)
    return sorted(score, key=lambda d: (-score[d], d))


class PrecomputedRetriever:
    """Retriever over stored rankings (``query text -> ranked ids``), for `run_evaluation`.

    Lets the tuning loop try several `c` values without searching Pinecone again.
    """

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings

    def search(self, query: str, k: int | None = None) -> list[SimpleNamespace]:
        """Return the stored ranking for `query` (top `k`) as objects with ``doc_id``."""
        return [SimpleNamespace(doc_id=d) for d in self.rankings[query][:k]]
