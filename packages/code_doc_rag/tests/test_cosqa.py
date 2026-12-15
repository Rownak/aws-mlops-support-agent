"""ingest/cosqa.py: selection, documents, truncation, upsert order, end-to-end with fakes.

No network: CosQA, the LLM, the embedder and Pinecone are all replaced by small fakes.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from code_doc_rag.config import CodeDataset, load_config
from code_doc_rag.ingest import cosqa
from code_doc_rag.ingest.common import dataset_config_hash
from code_doc_rag.ingest.cosqa import (
    CosqaData,
    build_documents,
    fit_metadata,
    ingest_cosqa,
    select_cosqa,
    truncate_tokens,
    upsert_namespaces,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "code_doc_rag.yaml"


class CharTokenizer:
    """One token per character: makes token limits easy to reason about."""

    def encode(self, text):
        return list(text)

    def decode(self, tokens):
        return "".join(tokens)


def make_data() -> CosqaData:
    corpus = {f"c{i}": f"def f{i}():\n    return {i}" for i in range(30)}
    return CosqaData(
        corpus=corpus,
        queries={f"q{i}": f"query {i}" for i in range(5)}
        | {f"v{i}": f"valid {i}" for i in range(4)},
        qrels={
            "test": {f"q{i}": [f"c{i}"] for i in range(5)},
            "valid": {f"v{i}": [f"c{10 + i}"] for i in range(4)},
        },
        revision="rev123",
    )


def make_cfg(tmp_path, n_queries=3, tune=2, pool=15):
    cfg = load_config(CONFIG_PATH).model_copy(deep=True)
    cfg.datasets.code = CodeDataset(
        name="cosqa",
        eval_split="test",
        tune_split="valid",
        n_queries=n_queries,
        pool_size=pool,
        tune_n_queries=tune,
    )
    cfg.description_gen.cache_path = str(tmp_path / "descriptions.jsonl")
    return cfg


def describe_all_items(data):
    return {cid: f"description of {cid}" for cid in data.corpus}


# --- selection --------------------------------------------------------------------


def test_selection_sizes_and_relevant_items_always_in_pool(tmp_path):
    data, cfg = make_data(), make_cfg(tmp_path)
    sel = select_cosqa(data, cfg.datasets.code, seed=42)
    assert len(sel.eval_queries) == 3 and len(sel.tune_queries) == 2
    assert len(sel.pool) == 15 and sel.pool == sorted(sel.pool)
    for q in sel.eval_queries + sel.tune_queries:
        assert set(sel.relevant[q]) <= set(sel.pool)


def test_smaller_eval_sample_is_a_prefix_of_a_bigger_one(tmp_path):
    data = make_data()
    small = select_cosqa(data, make_cfg(tmp_path, n_queries=2).datasets.code, seed=1)
    big = select_cosqa(data, make_cfg(tmp_path, n_queries=4).datasets.code, seed=1)
    assert big.eval_queries[:2] == small.eval_queries


def test_pool_smaller_than_relevant_items_is_an_error(tmp_path):
    cfg = make_cfg(tmp_path, n_queries=3, tune=2, pool=4)
    with pytest.raises(ValueError, match="smaller than the 5 relevant"):
        select_cosqa(make_data(), cfg.datasets.code, seed=1)


# --- documents --------------------------------------------------------------------


def build(tmp_path, descriptions=None, **kw):
    data, cfg = make_data(), make_cfg(tmp_path)
    sel = select_cosqa(data, cfg.datasets.code, 42)
    descriptions = describe_all_items(data) if descriptions is None else descriptions
    built = build_documents(
        sel,
        data,
        descriptions,
        cfg,
        snapshot_date="2026-12-13",
        config_hash="abc",
        tokenizer=CharTokenizer(),
        **kw,
    )
    return data, cfg, sel, built


def test_both_namespaces_hold_the_same_ids_in_the_same_order(tmp_path):
    _, _, sel, built = build(tmp_path)
    assert built.ids == sel.pool
    assert [d.metadata["doc_id"] for d in built.code_desc] == built.ids
    assert [d.metadata["doc_id"] for d in built.code_raw] == built.ids


def test_embedded_text_and_payload_per_namespace(tmp_path):
    data, cfg, _, built = build(tmp_path)
    desc, raw = built.code_desc[0], built.code_raw[0]
    cid = desc.metadata["doc_id"]
    assert desc.page_content == f"description of {cid}"  # what gets embedded
    assert desc.metadata["code"] == data.corpus[cid]  # full code kept
    assert raw.page_content == data.corpus[cid]
    assert raw.metadata["code"] == data.corpus[cid]
    assert "description" in desc.metadata and "description" not in raw.metadata


def test_metadata_fields_follow_design_5_1(tmp_path):
    _, cfg, _, built = build(tmp_path)
    m = built.code_desc[0].metadata
    assert m["source"] == "code" and m["corpus"] == "cosqa"
    assert m["corpus_version"] == "rev123" and m["snapshot_date"] == "2026-12-13"
    assert m["embedding_model"] == cfg.embedding.model
    assert m["uri"] == f"cosqa:{m['doc_id']}" and m["title"].startswith("def f")
    assert m["truncated"] is False and m["dataset_config_hash"] == "abc"
    assert "text" not in m  # reserved by LangChain's Pinecone store


def test_item_without_description_is_left_out_of_both_and_its_query_dropped(tmp_path):
    data = make_data()
    sel = select_cosqa(data, make_cfg(tmp_path).datasets.code, 42)
    victim_query = sel.eval_queries[0]
    victim_item = sel.relevant[victim_query][0]
    descriptions = {c: "d" for c in data.corpus if c != victim_item}
    _, _, _, built = build(tmp_path, descriptions)
    assert victim_item in built.left_out and victim_item not in built.ids
    for docs in (built.code_desc, built.code_raw):
        assert victim_item not in {d.metadata["doc_id"] for d in docs}
    assert victim_query in built.dropped_queries
    assert victim_query not in built.eval_queries + built.tune_queries


def test_raw_text_is_cut_to_the_embedding_limit_but_code_metadata_stays_full(tmp_path, monkeypatch):
    monkeypatch.setattr(cosqa, "EMBED_TOKEN_LIMIT", 10)
    data, _, _, built = build(tmp_path)
    assert built.embed_truncations == len(built.ids)  # every sample code is > 10 chars
    raw = built.code_raw[0]
    assert len(raw.page_content) == 10
    assert raw.metadata["code"] == data.corpus[raw.metadata["doc_id"]]
    assert all(d.page_content.startswith("description") for d in built.code_desc)  # desc untouched
    assert built.metadata_truncations == (0, 0)


def test_truncate_tokens():
    tok = CharTokenizer()
    assert truncate_tokens("abc", 5, tok) == ("abc", False)
    assert truncate_tokens("abcdef", 4, tok) == ("abcd", True)


# --- metadata size ----------------------------------------------------------------


def size(meta, text):
    return len(json.dumps({**meta, "text": text}, ensure_ascii=False).encode())


def test_fit_metadata_leaves_small_records_alone():
    meta = {"code": "x = 1", "truncated": False}
    assert fit_metadata(meta, "x = 1", limit=1000) == (meta, False)


def test_fit_metadata_truncates_code_flags_it_and_fits():
    meta = {"doc_id": "c1", "code": "é" * 500, "truncated": False}  # multi-byte on purpose
    fitted, cut = fit_metadata(meta, "short", limit=400)
    assert cut is True and fitted["truncated"] is True
    assert size(fitted, "short") <= 400
    assert 0 < len(fitted["code"]) < 500 and set(fitted["code"]) == {"é"}
    assert meta["truncated"] is False and len(meta["code"]) == 500  # input not mutated


def test_fit_metadata_raises_when_nothing_can_be_cut():
    with pytest.raises(ValueError, match="even without code"):
        fit_metadata({"code": "x", "truncated": False}, "t" * 500, limit=100)


def test_oversize_items_are_kept_flagged_and_counted(tmp_path, monkeypatch):
    _, _, _, normal = build(tmp_path)
    biggest = max(size(d.metadata, d.page_content) for d in normal.code_desc)
    monkeypatch.setattr(cosqa, "METADATA_LIMIT_BYTES", biggest - 5)  # only the largest overflow
    _, _, _, built = build(tmp_path)
    assert built.ids == normal.ids  # nothing dropped: qrels stay valid
    flagged = [d for d in built.code_desc if d.metadata["truncated"]]
    assert 0 < len(flagged) == built.metadata_truncations[0]
    assert all(size(d.metadata, d.page_content) <= biggest - 5 for d in built.code_desc)


# --- upsert -----------------------------------------------------------------------


class FakeIndex:
    """Stands in for the Pinecone index: `stored` maps namespace -> {id: hash}."""

    def __init__(self, stored):
        self.stored = stored

    def fetch(self, ids, namespace):
        ns = self.stored.get(namespace, {})
        vectors = {
            i: SimpleNamespace(metadata={"dataset_config_hash": ns[i]}) for i in ids if i in ns
        }
        return SimpleNamespace(vectors=vectors)


class FakeVectorStore:
    def __init__(self, log, namespace, stored, delete_error=None):
        self.log, self.namespace, self.delete_error = log, namespace, delete_error
        self.index = FakeIndex(stored)

    def delete(self, **kw):
        self.log.append(("delete", self.namespace, kw))
        if self.delete_error:
            raise self.delete_error

    def add_documents(self, docs, ids):
        self.log.append(("add", self.namespace, len(docs), list(ids)))


class FakeStore:
    def __init__(self, compat_error=None, delete_error=None, stored=None):
        self.log: list = []
        self.compat_error, self.delete_error = compat_error, delete_error
        self.stored = stored or {}
        self.collection = None

    def set_collection(self, name):
        self.collection = name

    def create_collection(self, **kw):
        self.log.append(("create", kw))

    def check_compatible(self, model, metric):
        self.log.append(("check", model, metric))
        if self.compat_error:
            raise self.compat_error

    def get_store(self, namespace=None):
        return FakeVectorStore(self.log, namespace, self.stored, self.delete_error)


def test_upsert_creates_cosine_index_checks_then_clears_and_adds_both_namespaces(tmp_path):
    _, cfg, _, built = build(tmp_path)
    store = FakeStore()
    outcomes = upsert_namespaces(store, cfg, built, "abc")
    assert store.log[0] == ("create", {"use_sparse": False})
    assert store.log[1] == ("check", "text-embedding-3-small", "cosine")
    kinds = [(e[0], e[1]) for e in store.log[2:]]
    assert kinds == [
        ("delete", "code-desc"),
        ("add", "code-desc"),
        ("delete", "code-raw"),
        ("add", "code-raw"),
    ]
    adds = [e for e in store.log if e[0] == "add"]
    assert adds[0][3] == adds[1][3] == built.ids  # identical ids, upserted with ids=doc_id
    assert [(o.namespace, o.status, o.count) for o in outcomes] == [
        ("code-desc", "rebuilt", 15),
        ("code-raw", "rebuilt", 15),
    ]


def test_current_namespaces_are_skipped_without_embedding_and_force_rebuilds(tmp_path):
    _, cfg, _, built = build(tmp_path)
    current = {ns: dict.fromkeys(built.ids, "abc") for ns in ("code-desc", "code-raw")}
    store = FakeStore(stored=current)
    outcomes = upsert_namespaces(store, cfg, built, "abc")
    assert [o.status for o in outcomes] == ["skipped", "skipped"]
    assert not [e for e in store.log if e[0] in ("add", "delete")]  # no embedding, no clearing

    forced = FakeStore(stored=current)
    assert [o.status for o in upsert_namespaces(forced, cfg, built, "abc", force=True)] == [
        "rebuilt",
        "rebuilt",
    ]


def test_stale_hash_or_missing_id_rebuilds_only_that_namespace(tmp_path):
    _, cfg, _, built = build(tmp_path)
    stored = {
        "code-desc": dict.fromkeys(built.ids, "OLD"),  # built from another config
        "code-raw": dict.fromkeys(built.ids[:-1], "abc"),  # one id missing (interrupted run)
    }
    outcomes = upsert_namespaces(FakeStore(stored=stored), cfg, built, "abc")
    assert [o.status for o in outcomes] == ["rebuilt", "rebuilt"]
    stored["code-raw"] = dict.fromkeys(built.ids, "abc")
    mixed = upsert_namespaces(FakeStore(stored=stored), cfg, built, "abc")
    assert [o.status for o in mixed] == ["rebuilt", "skipped"]


def test_incompatible_index_stops_before_any_write(tmp_path):
    _, cfg, _, built = build(tmp_path)
    store = FakeStore(compat_error=ValueError("dimension 3072"))
    with pytest.raises(ValueError, match="dimension"):
        upsert_namespaces(store, cfg, built, "abc")
    assert all(e[0] in ("create", "check") for e in store.log)


def test_clearing_a_namespace_that_does_not_exist_yet_is_fine(tmp_path):
    _, cfg, _, built = build(tmp_path)
    store = FakeStore(delete_error=RuntimeError("Namespace not found"))
    upsert_namespaces(store, cfg, built, "abc")
    assert sum(e[0] == "add" for e in store.log) == 2


def test_other_delete_errors_are_not_swallowed(tmp_path):
    _, cfg, _, built = build(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        upsert_namespaces(FakeStore(delete_error=RuntimeError("boom")), cfg, built, "abc")


# --- end to end -------------------------------------------------------------------


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content="A description.", usage_metadata={})


def test_ingest_end_to_end_and_rerun_makes_no_new_description_calls(tmp_path, monkeypatch):
    data, cfg = make_data(), make_cfg(tmp_path)
    monkeypatch.setattr(cosqa, "load_cosqa", lambda cache_dir: data)
    monkeypatch.setattr(cosqa, "Tokenizer", CharTokenizer)
    manifest = tmp_path / "manifest.json"

    llm, store = FakeLLM(), FakeStore()
    res = ingest_cosqa(cfg, store, llm, manifest_path=manifest, today=lambda: "2026-12-13")
    assert (res.pool_size, res.indexed, res.left_out) == (15, 15, [])
    assert llm.calls == 15 and res.description_calls == 15
    assert store.collection == "code-doc-rag"
    assert res.config_hash == dataset_config_hash(cfg.datasets.model_dump(mode="json"))

    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(m["eval"]) == 3 and len(m["tune"]) == 2 and m["dropped_queries"] == []
    assert m["eval"][0]["text"].startswith("query") and m["eval"][0]["relevant"]

    llm2 = FakeLLM()
    again = ingest_cosqa(cfg, FakeStore(), llm2, manifest_path=manifest)
    assert llm2.calls == 0 and again.description_calls == 0
    assert again.description_cache_hits == 15


def test_changed_dataset_config_changes_the_hash(tmp_path):
    cfg = make_cfg(tmp_path)
    other = make_cfg(tmp_path, pool=16)
    h = lambda c: dataset_config_hash(c.datasets.model_dump(mode="json"))  # noqa: E731
    assert h(cfg) != h(other)
