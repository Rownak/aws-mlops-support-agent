"""eval_retrieval.py: scoring, paired CI, stale-namespace guard and the results files."""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from code_doc_rag import cli, eval_retrieval
from code_doc_rag.config import load_config
from code_doc_rag.ingest.common import dataset_config_hash
from langchain_core.documents import Document

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "code_doc_rag.yaml"
CFG = load_config(CONFIG_PATH)
HASH = dataset_config_hash(CFG.datasets.model_dump(mode="json"))


class FakeVS:
    """A namespace: `ranking` maps query text -> ranked doc ids; `stored` is the fetchable ids."""

    def __init__(self, ranking, stored_hash=HASH, stored=("d1", "d2", "d3")):
        self.ranking = ranking
        self.index = self
        self._vectors = {
            i: SimpleNamespace(metadata={"dataset_config_hash": stored_hash}) for i in stored
        }

    def fetch(self, ids, namespace):
        return SimpleNamespace(vectors={i: self._vectors[i] for i in ids if i in self._vectors})

    def similarity_search_with_relevance_scores(self, query, k):
        return [
            (Document(page_content="", metadata={"doc_id": d}), 1.0)
            for d in self.ranking[query][:k]
        ]


class FakeStore:
    def __init__(self, by_namespace):
        self.by_namespace = by_namespace

    def get_store(self, namespace):
        return self.by_namespace[namespace]


def test_evaluate_namespace_scores_each_query():
    vs = FakeVS({"a": ["d1", "d2"], "b": ["d2", "d3"]})
    run = eval_retrieval.evaluate_namespace(
        vs, {"a": "a", "b": "b"}, {"a": ["d1"], "b": ["d1"]}, ["recall@5", "mrr@10"], "x", "toy"
    )
    assert run.metrics == {"recall@5": 0.5, "mrr@10": 0.5}  # query a hits at rank 1, b misses


def test_compare_identical_systems_gives_a_ci_containing_zero():
    vs = FakeVS({"a": ["d1"], "b": ["d2"], "c": ["d1"]})
    args = ({"a": "a", "b": "b", "c": "c"}, {"a": ["d1"], "b": ["d1"], "c": ["d1"]})
    run = eval_retrieval.evaluate_namespace(vs, *args, ["recall@5"], "x", "toy")
    diff = eval_retrieval.compare(run, run, ["recall@5"], seed=1)["recall@5"]
    assert diff["mean_diff"] == 0 and diff["ci_low"] <= 0 <= diff["ci_high"]


def test_stale_hash_or_missing_id_stops_with_a_clear_error():
    stale = FakeVS({}, stored_hash="old")
    with pytest.raises(ValueError, match="Re-run `code-doc-rag ingest`"):
        eval_retrieval.check_namespace_current(stale, "code-desc", ["d1"], HASH)
    with pytest.raises(ValueError, match="missing items"):
        eval_retrieval.check_namespace_current(FakeVS({}), "code-desc", ["zzz"], HASH)
    eval_retrieval.check_namespace_current(FakeVS({}), "code-desc", ["d1", "d2"], HASH)


def _patch_data(monkeypatch):
    cosqa = SimpleNamespace(queries={"q1": "find d1", "q2": "find d2"})
    csel = SimpleNamespace(
        eval_queries=["q1", "q2"], relevant={"q1": ["d1"], "q2": ["d2"]}, pool=["d1", "d2", "d3"]
    )
    fresh = SimpleNamespace(queries={"f1": {"text": "doc q"}})
    dsel = SimpleNamespace(eval_queries=["f1"], relevant={"f1": ["d3"]}, corpus=["d1", "d2", "d3"])
    monkeypatch.setattr(eval_retrieval, "load_cosqa", lambda cache_dir: cosqa)
    monkeypatch.setattr(eval_retrieval, "select_cosqa", lambda *a: csel)
    monkeypatch.setattr(eval_retrieval, "load_freshstack", lambda cache_dir: fresh)
    monkeypatch.setattr(eval_retrieval, "select_docs", lambda *a: dsel)


def _store(desc_hash=HASH):
    return FakeStore(
        {
            "code-desc": FakeVS({"find d1": ["d1", "d2"], "find d2": ["d2", "d1"]}, desc_hash),
            "code-raw": FakeVS({"find d1": ["d2", "d1"], "find d2": ["d2", "d1"]}),
            "docs": FakeVS({"doc q": ["d3"]}),
        }
    )


def test_run_retrieval_writes_results_and_is_repeatable(monkeypatch, tmp_path):
    _patch_data(monkeypatch)
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    first = eval_retrieval.run_retrieval(CFG, _store(), out_dir=tmp_path / "a", now=now)
    second = eval_retrieval.run_retrieval(CFG, _store(), out_dir=tmp_path / "b", now=now)

    assert first.name == "20260102-030405"
    res = json.loads((first / "results.json").read_text(encoding="utf-8"))
    assert res["code"]["n_queries"] == 2 and res["code"]["pool_size"] == 3
    assert res["seed"] == CFG.datasets.seed and res["role_models"] == CFG.role_models()
    assert res["code"]["systems"]["code-desc"]["mrr@10"] == 1.0
    assert res["code"]["systems"]["code-raw"]["mrr@10"] == 0.75
    assert res["docs"]["metrics"]["recall@5"] == 1.0
    assert "n_queries=2, pool_size=3" in (first / "results.md").read_text(encoding="utf-8")
    # same inputs and seed -> identical numbers (acceptance criterion)
    assert res == json.loads((second / "results.json").read_text(encoding="utf-8"))


def test_run_retrieval_refuses_a_stale_namespace_before_searching(monkeypatch, tmp_path):
    _patch_data(monkeypatch)
    with pytest.raises(ValueError, match="different dataset config"):
        eval_retrieval.run_retrieval(CFG, _store(desc_hash="old"), out_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_cli_eval_retrieval_parses_and_runs(monkeypatch, capsys, tmp_path):
    args = cli.build_parser().parse_args(["eval", "retrieval", "--out-dir", str(tmp_path)])
    assert (args.command, args.eval_command) == ("eval", "retrieval")

    class Store:
        def check_compatible(self, model, metric):
            self.checked = (model, metric)

    store = Store()
    monkeypatch.setattr(eval_retrieval, "run_retrieval", lambda *a, **k: tmp_path / "t")
    cli.run_eval_retrieval(args, CFG, store)
    assert store.checked == (CFG.embedding.model, CFG.embedding.metric)
    assert "results.md" in capsys.readouterr().out


def test_compare_results_flags_only_changes_beyond_the_tolerance():
    a = {
        "seed": 42,
        "code": {"systems": {"x": {"recall@5": 0.600}}, "difference": {"m": {"ci_low": -0.11}}},
    }
    b = {
        "seed": 42,
        "code": {"systems": {"x": {"recall@5": 0.615}}, "difference": {"m": {"ci_low": -0.14}}},
    }
    bad = eval_retrieval.compare_results(a, b, tolerance=0.02)
    assert len(bad) == 1 and "ci_low" in bad[0]  # 0.015 is fine, 0.03 is not
    assert eval_retrieval.compare_results(a, a) == []
    assert eval_retrieval.compare_results(a, {"seed": 42}) != []  # missing numbers are flagged


def test_cli_eval_compare_exit_codes(tmp_path, capsys):
    f1, f2 = tmp_path / "1.json", tmp_path / "2.json"
    f1.write_text(json.dumps({"m": 0.50}), encoding="utf-8")
    f2.write_text(json.dumps({"m": 0.51}), encoding="utf-8")
    with pytest.raises(SystemExit) as ok:
        cli.main(["eval", "compare", str(f1), str(f2)])
    assert ok.value.code == 0 and "OK" in capsys.readouterr().out
    f2.write_text(json.dumps({"m": 0.60}), encoding="utf-8")
    with pytest.raises(SystemExit) as bad:
        cli.main(["eval", "compare", str(f1), str(f2)])
    assert bad.value.code == 1


# --- Sprint 2 phase 0: overlap ---------------------------------------------------------------


def test_check_same_ids():
    assert eval_retrieval.check_same_ids({"a", "b"}, {"b", "a"}) == {"count": 2}
    with pytest.raises(ValueError, match="1 ids only in the first, 0 only in the second"):
        eval_retrieval.check_same_ids({"a", "b"}, {"a"})


def test_namespace_ids_flattens_pages():
    vs = SimpleNamespace(index=SimpleNamespace(list=lambda namespace: iter([["a", "b"], ["c"]])))
    assert eval_retrieval.namespace_ids(vs, "ns") == {"a", "b", "c"}


def test_overlap_counts_hand_built():
    desc = {"q1": 1, "q2": 1, "q3": None, "q4": None, "q5": 8}
    raw = {"q1": 2, "q2": None, "q3": 3, "q4": None, "q5": 2}
    c5 = eval_retrieval.overlap_counts(desc, raw, 5)
    assert (c5["both"], c5["only_desc"], c5["only_raw"], c5["neither"]) == (1, 1, 2, 1)
    assert c5["either"] == 0.8 and c5["best_single"] == 0.6  # q5 desc rank 8 is outside k=5
    c10 = eval_retrieval.overlap_counts(desc, raw, 10)
    assert (c10["both"], c10["only_desc"], c10["only_raw"], c10["neither"]) == (2, 1, 1, 1)


def test_fusion_gate_boundary():
    base = {"either": 0.60, "best_single": 0.55}
    assert eval_retrieval.fusion_gate(base)["build_fusion"] is True
    assert (
        eval_retrieval.fusion_gate({"either": 0.59, "best_single": 0.55})["build_fusion"] is False
    )


def test_relevant_ranks_and_examples():
    vs = FakeVS({"a": ["d2", "d1"], "b": ["d2", "d3"]})
    run = eval_retrieval.evaluate_namespace(
        vs, {"a": "a", "b": "b"}, {"a": ["d1"], "b": ["d1"]}, ["recall@5"], "x", "toy"
    )
    rel = {"a": ["d1"], "b": ["d1"]}
    ranks = eval_retrieval.relevant_ranks(run, rel)
    assert ranks == {"a": 2, "b": None}
    ex = eval_retrieval.list_examples({"a": "qa", "b": "qb"}, rel, ranks, {"a": None, "b": None})
    assert [e["query_id"] for e in ex["only_desc"]] == ["a"]
    assert [e["query_id"] for e in ex["neither"]] == ["b"] and ex["only_raw"] == []
