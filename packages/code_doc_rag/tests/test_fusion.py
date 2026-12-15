"""fusion.py: RRF on hand-computed rankings, single-list docs, deterministic ties."""

import pytest
from code_doc_rag.fusion import PrecomputedRetriever, rrf


def test_rrf_hand_computed():
    # c=60: a = 1/61 + 1/62, b = 1/62 + 1/61 (equal), c = 1/63. a and b tie -> by id.
    assert rrf([["a", "b", "c"], ["b", "a"]], c=60) == ["a", "b", "c"]
    # c=1: x = 1/2 + 1/3, y = 1/3 + 1/2 ... use asymmetric lists instead
    assert rrf([["x", "y"], ["x", "z"]], c=1) == ["x", "y", "z"]


def test_rrf_scores_exactly():
    out = rrf([["a", "b"], ["b"]], c=1)  # a = 1/2, b = 1/3 + 1/2
    assert out == ["b", "a"]


def test_doc_in_one_list_only_is_kept():
    assert rrf([["a"], ["b"]], c=60) == ["a", "b"]  # equal scores, id order


def test_ties_are_deterministic_regardless_of_input_order():
    assert rrf([["b"], ["a"]]) == rrf([["a"], ["b"]]) == ["a", "b"]


def test_empty():
    assert rrf([[], []]) == []


def test_precomputed_retriever_cuts_to_k():
    r = PrecomputedRetriever({"q": ["a", "b", "c"]})
    assert [x.doc_id for x in r.search("q", 2)] == ["a", "b"]
    with pytest.raises(KeyError):
        r.search("other", 1)
