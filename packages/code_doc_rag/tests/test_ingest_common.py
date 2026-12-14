"""Sampling, pool and config-hash rules from design §9.2."""

import pytest
from code_doc_rag.ingest.common import (
    build_pool,
    check_config_hash,
    dataset_config_hash,
    sample_eval_and_tune,
    sample_queries,
)

IDS = [f"q{i}" for i in range(100)]


def test_samples_are_nested_prefixes_of_one_permutation():
    small, big = sample_queries(IDS, 10, seed=42), sample_queries(IDS, 40, seed=42)
    assert big[:10] == small
    assert len(set(big)) == 40


def test_sampling_is_reproducible_and_seed_dependent_and_input_order_free():
    assert sample_queries(IDS, 20, 42) == sample_queries(list(reversed(IDS)), 20, 42)
    assert sample_queries(IDS, 20, 42) != sample_queries(IDS, 20, 43)


def test_sampling_more_than_available_is_an_error():
    with pytest.raises(ValueError, match="only 100"):
        sample_queries(IDS, 101, 42)


def test_eval_and_tune_are_disjoint_and_eval_stays_nested_as_it_grows():
    ev, tune = sample_eval_and_tune(IDS, 30, 20, seed=42)
    assert not set(ev) & set(tune)
    ev_big, tune_big = sample_eval_and_tune(IDS, 80, 20, seed=42)
    assert tune_big == tune  # tune does not move when eval grows
    assert ev_big[:30] == ev
    assert not set(ev_big) & set(tune_big)


def test_eval_plus_tune_larger_than_available_is_an_error():
    with pytest.raises(ValueError, match="only 100"):
        sample_eval_and_tune(IDS, 90, 20, seed=42)


CORPUS = [f"d{i}" for i in range(50)]


def test_pool_always_contains_every_relevant_item_and_has_exact_size():
    relevant = {"d3", "d17", "d49"}
    pool = build_pool(relevant, CORPUS, pool_size=20, seed=42)
    assert relevant <= set(pool)
    assert len(pool) == len(set(pool)) == 20
    assert set(pool) <= set(CORPUS)


def test_pool_is_deterministic_and_distractors_depend_on_seed():
    relevant = {"d1"}
    assert build_pool(relevant, CORPUS, 10, 42) == build_pool(relevant, CORPUS, 10, 42)
    assert build_pool(relevant, CORPUS, 10, 42) != build_pool(relevant, CORPUS, 10, 7)


def test_pool_smaller_than_relevant_count_is_an_error():
    with pytest.raises(ValueError, match="smaller than the 3 relevant"):
        build_pool({"d1", "d2", "d3"}, CORPUS, pool_size=2, seed=42)


def test_pool_equal_to_relevant_count_has_no_distractors():
    assert build_pool({"d1", "d2"}, CORPUS, pool_size=2, seed=42) == ["d1", "d2"]


def test_pool_larger_than_corpus_is_an_error():
    with pytest.raises(ValueError, match="distractors"):
        build_pool({"d1"}, CORPUS, pool_size=51, seed=42)


SECTION = {"seed": 42, "code": {"n_queries": 200, "pool_size": 5000}}


def test_config_hash_ignores_key_order_but_changes_with_any_value():
    reordered = {"code": {"pool_size": 5000, "n_queries": 200}, "seed": 42}
    assert dataset_config_hash(SECTION) == dataset_config_hash(reordered)
    changed = {"seed": 42, "code": {"n_queries": 201, "pool_size": 5000}}
    assert dataset_config_hash(SECTION) != dataset_config_hash(changed)


def test_stale_config_hash_is_refused_and_current_is_accepted():
    stored = dataset_config_hash(SECTION)
    check_config_hash(stored, SECTION)  # no error
    changed = {"seed": 42, "code": {"n_queries": 300, "pool_size": 5000}}
    with pytest.raises(ValueError, match="hash mismatch"):
        check_config_hash(stored, changed)
    with pytest.raises(ValueError, match="hash mismatch"):
        check_config_hash(None, SECTION)
