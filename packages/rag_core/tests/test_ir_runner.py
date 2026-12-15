from dataclasses import dataclass

from langchain_core.documents import Document
from rag_core.evals.ir_runner import run_evaluation
from rag_core.retriever.base import SearchResult


@dataclass
class _Query:
    query_id: str
    text: str


class _FakeRetriever:
    """Returns a fixed ranking regardless of query text; k caps the result."""

    def __init__(self, ranking: list[str]):
        self._ranking = ranking

    def search(self, query: str, k: int) -> list[SearchResult]:
        return [
            SearchResult(
                doc_id=doc_id, document=Document(page_content=""), score=1.0, score_type="bm25"
            )
            for doc_id in self._ranking[:k]
        ]


QUERIES = {"q1": _Query("q1", "irrelevant text")}
QRELS = {"q1": {"d1": 2, "d3": 1}}


def test_run_evaluation_computes_requested_metrics():
    retriever = _FakeRetriever(["d1", "d2", "d3", "d4"])
    result = run_evaluation(
        retriever=retriever,
        queries=QUERIES,
        qrels=QRELS,
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["ndcg@10", "recall@100", "mrr@10", "precision@10"],
    )

    assert set(result.metrics) == {"ndcg@10", "recall@100", "mrr@10", "precision@10"}
    assert result.metrics["recall@100"] == 1.0  # both relevant docs retrieved
    assert result.metrics["mrr@10"] == 1.0  # d1 is rank 1
    assert result.dataset == "toy"


def test_per_query_keeps_only_ndcg_at_10():
    retriever = _FakeRetriever(["d1", "d2", "d3", "d4"])
    result = run_evaluation(
        retriever=retriever,
        queries=QUERIES,
        qrels=QRELS,
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["recall@100"],
    )

    assert len(result.per_query) == 1
    pq = result.per_query[0]
    assert pq.query_id == "q1"
    assert 0.0 < pq.ndcg_at_10 < 1.0  # d1 (gain 2) ranked first but d3 (gain 1) not second
    assert pq.retrieved == ["d1", "d2", "d3", "d4"]


def test_fetch_k_covers_the_widest_requested_metric():
    # recall@100 needs 100 candidates even though the retriever only has 4.
    retriever = _FakeRetriever(["d1", "d2", "d3", "d4"])
    result = run_evaluation(
        retriever=retriever,
        queries=QUERIES,
        qrels=QRELS,
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["recall@100"],
    )
    assert result.metrics["recall@100"] == 1.0


def test_limit_caps_query_count():
    queries = {"q1": _Query("q1", "a"), "q2": _Query("q2", "b")}
    retriever = _FakeRetriever(["d1"])
    result = run_evaluation(
        retriever=retriever,
        queries=queries,
        qrels={},
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["ndcg@10"],
        limit=1,
    )
    assert len(result.per_query) == 1


def test_per_query_scores_hold_every_requested_metric():
    result = run_evaluation(
        retriever=_FakeRetriever(["d1", "d2", "d3", "d4"]),
        queries=QUERIES,
        qrels=QRELS,
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["recall@10", "mrr@10"],
    )

    # Both relevant docs are in the top 10 (recall 1) and d1 is rank 1 (mrr 1).
    assert result.per_query[0].scores == {"recall@10": 1.0, "mrr@10": 1.0}


def test_per_query_scores_default_is_empty():
    from rag_core.evals.ir_runner import PerQueryResult

    pq = PerQueryResult(query_id="q", ndcg_at_10=0.5, latency_ms=1, retrieved=["d"])
    assert pq.scores == {}
    other = PerQueryResult(query_id="q2", ndcg_at_10=0.5, latency_ms=1, retrieved=[])
    assert other.scores is not pq.scores  # no shared mutable default


def test_recall_at_5_only_counts_the_top_five():
    result = run_evaluation(
        retriever=_FakeRetriever(["x1", "x2", "x3", "x4", "x5", "d1", "d3"]),
        queries=QUERIES,
        qrels=QRELS,
        experiment="fake",
        config={},
        dataset="toy",
        metrics=["recall@5", "recall@10"],
    )

    # Both relevant docs sit at ranks 6 and 7: missed at 5, found at 10.
    assert result.metrics == {"recall@5": 0.0, "recall@10": 1.0}
