"""Seeded sampling, pool building and the dataset config hash (design §5.2, §9.2).

Pure functions over plain ids, so the rules are testable without any dataset.
"""

import hashlib
import json
import random
from collections.abc import Collection, Iterable


def seeded_permutation(ids: Iterable[str], seed: int) -> list[str]:
    """A reproducible shuffle of `ids`. Input is sorted first, so input order can't matter."""
    out = sorted(set(ids))
    random.Random(seed).shuffle(out)
    return out


def sample_queries(ids: Iterable[str], n: int, seed: int) -> list[str]:
    """First `n` of one seeded permutation, so a smaller sample is a prefix of a bigger one."""
    perm = seeded_permutation(ids, seed)
    if n > len(perm):
        raise ValueError(f"asked for {n} queries but only {len(perm)} are available")
    return perm[:n]


def sample_eval_and_tune(
    ids: Iterable[str], n_eval: int, n_tune: int, seed: int
) -> tuple[list[str], list[str]]:
    """Eval and tune queries drawn from one pool of ids (FreshStack has a single split).

    Eval is the head of the permutation and tune the tail, so the two never overlap and
    eval can still grow to any `n_eval <= len - n_tune` without touching tune.
    """
    perm = seeded_permutation(ids, seed)
    if n_eval + n_tune > len(perm):
        raise ValueError(
            f"{n_eval} eval + {n_tune} tune queries requested but only {len(perm)} are available"
        )
    return perm[:n_eval], perm[len(perm) - n_tune :]


def build_pool(
    relevant: Collection[str], corpus_ids: Iterable[str], pool_size: int, seed: int
) -> list[str]:
    """Pool = every relevant item, then seeded distractors up to `pool_size` in total.

    `relevant` must hold the relevant items of ALL sampled queries (eval and tune), so
    both can be scored against the same index. Result is sorted for stable output.
    """
    relevant = set(relevant)
    if pool_size < len(relevant):
        raise ValueError(
            f"pool_size={pool_size} is smaller than the {len(relevant)} relevant items "
            "that must be indexed"
        )
    distractors = seeded_permutation(set(corpus_ids) - relevant, seed)
    n_missing = pool_size - len(relevant)
    if n_missing > len(distractors):
        raise ValueError(
            f"pool_size={pool_size} needs {n_missing} distractors but only "
            f"{len(distractors)} non-relevant items exist"
        )
    return sorted(relevant | set(distractors[:n_missing]))


def dataset_config_hash(datasets_section: dict) -> str:
    """Stable hash of the `datasets` config (seed, sizes, splits); stored with each namespace.

    Canonical JSON (sorted keys), so key order in the YAML cannot change the hash.
    """
    canonical = json.dumps(datasets_section, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def check_config_hash(stored: str | None, datasets_section: dict) -> None:
    """Refuse to run against a namespace built from a different dataset config (§9.2 rule 5)."""
    current = dataset_config_hash(datasets_section)
    if stored != current:
        raise ValueError(
            f"Dataset config hash mismatch: the namespace was built with {stored!r} but the "
            f"current config hashes to {current!r}. Re-run ingest."
        )
