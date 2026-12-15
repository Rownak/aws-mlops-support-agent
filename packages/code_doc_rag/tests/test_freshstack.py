"""ingest/freshstack.py: docs-only rule, query labels, head/tail split, documents, cost check."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from code_doc_rag.config import DocsDataset, load_config
from code_doc_rag.ingest import cosqa, freshstack
from code_doc_rag.ingest.freshstack import (
    FreshstackData,
    build_docs_documents,
    ingest_freshstack,
    is_doc_chunk,
    select_docs,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "code_doc_rag.yaml"
LONG = "x" * 50


class CharTokenizer:
    def encode(self, text):
        return list(text)

    def decode(self, tokens):
        return "".join(tokens)


def make_data() -> FreshstackData:
    chunks = {
        "d1": {"text": LONG, "url": "https://github.com/o/r/blob/main/docs/a.md"},
        "d2": {"text": LONG, "url": "https://github.com/o/r/blob/main/src/code.py"},
        "d3": {"text": LONG, "url": "https://github.com/o/r/blob/main/nb/demo.ipynb"},
        "d4": {"text": "tiny", "url": "https://github.com/o/r/blob/main/docs/short.md"},
        "d5": {"text": LONG, "url": "https://github.com/o/r/blob/main/docs/b.MDX"},
        "d6": {"text": LONG, "url": "https://github.com/o/r/blob/main/requirements.txt"},
        "d7": {"text": LONG, "url": "https://github.com/o/r/blob/main/docs/c.rst"},
    }
    queries = {
        "q1": {"text": "one", "relevant": {"d1", "d2"}},  # mixed -> keeps d1 only
        "q2": {"text": "two", "relevant": {"d2"}},  # code only -> dropped
        "q3": {"text": "three", "relevant": {"d3"}},
        "q4": {"text": "four", "relevant": {"d5", "d1"}},
        "q5": {"text": "five", "relevant": {"d4"}},  # only a too-short chunk -> dropped
        "q6": {"text": "six", "relevant": {"d6"}},  # only a .txt chunk -> dropped
    }
    return FreshstackData(chunks, queries, "rev9")


def make_cfg(n=2, tune=1, cap=None):
    cfg = load_config(CONFIG_PATH).model_copy(deep=True)
    cfg.datasets.docs = DocsDataset(
        name="freshstack-langchain", n_queries=n, tune_n_queries=tune, max_corpus_chunks=cap
    )
    return cfg


def test_docs_only_rule():
    assert is_doc_chunk("a/b.md", LONG) and is_doc_chunk("a/b.MDX", LONG)
    assert is_doc_chunk("a/b.rst", LONG) and is_doc_chunk("a/b.ipynb", LONG)
    assert not is_doc_chunk("a/b.py", LONG)
    assert not is_doc_chunk("a/requirements.txt", LONG)  # .txt is excluded
    assert not is_doc_chunk("a/b.md", "x" * 19)  # under 20 characters
    assert is_doc_chunk("a/b.md", "x" * 20)


def test_selection_labels_are_the_union_restricted_to_doc_chunks():
    sel = select_docs(make_data(), make_cfg().datasets.docs, seed=7)
    assert sel.corpus == ["d1", "d3", "d5", "d7"] and sel.n_doc_chunks == 4
    assert sel.dropped_queries == ["q2", "q5", "q6"]
    # all 3 usable queries are sampled (2 eval + 1 tune), so every label set is visible
    assert sel.relevant == {"q1": ["d1"], "q3": ["d3"], "q4": ["d1", "d5"]}


def test_eval_and_tune_are_disjoint_head_and_tail():
    data = make_data()
    sel = select_docs(data, make_cfg(n=2, tune=1).datasets.docs, seed=7)
    assert len(sel.eval_queries) == 2 and len(sel.tune_queries) == 1
    assert not set(sel.eval_queries) & set(sel.tune_queries)
    assert set(sel.eval_queries + sel.tune_queries) == {"q1", "q3", "q4"}
    smaller = select_docs(data, make_cfg(n=1, tune=1).datasets.docs, seed=7)
    assert smaller.eval_queries == sel.eval_queries[:1]  # nested
    assert smaller.tune_queries == sel.tune_queries


def test_asking_for_more_queries_than_usable_is_an_error():
    with pytest.raises(ValueError, match="available"):
        select_docs(make_data(), make_cfg(n=3, tune=1).datasets.docs, seed=7)


def test_corpus_cap_keeps_all_relevant_chunks():
    sel = select_docs(make_data(), make_cfg(cap=3).datasets.docs, seed=7)
    needed = {c for cids in sel.relevant.values() for c in cids}
    assert len(sel.corpus) == 3 and needed <= set(sel.corpus)


def test_documents_carry_chunk_text_title_uri_and_design_metadata():
    data, cfg = make_data(), make_cfg()
    sel = select_docs(data, cfg.datasets.docs, 7)
    built = build_docs_documents(sel, data, cfg, config_hash="abc", tokenizer=CharTokenizer())
    d = built.docs[0]
    assert [x.metadata["doc_id"] for x in built.docs] == sel.corpus
    assert d.page_content == LONG and d.metadata["chunk_text"] == LONG
    m = d.metadata
    assert m["source"] == "docs" and m["corpus"] == "freshstack-langchain"
    assert m["title"] == "a.md" and m["uri"].endswith("docs/a.md")
    assert m["corpus_version"] == "rev9" and m["snapshot_date"] == "2024-10"
    assert m["embedding_model"] == cfg.embedding.model
    assert m["truncated"] is False and m["dataset_config_hash"] == "abc"
    assert "text" not in m
    assert built.embed_tokens == 4 * len(LONG) and built.embed_truncations == 0


def test_estimated_cost_uses_the_embedding_price():
    data, cfg = make_data(), make_cfg()
    sel = select_docs(data, cfg.datasets.docs, 7)
    built = build_docs_documents(sel, data, cfg, config_hash="h", tokenizer=CharTokenizer())
    built.embed_tokens = 14_000_000
    assert built.estimated_usd == pytest.approx(0.28)


def test_long_chunk_is_cut_for_embedding_but_chunk_text_stays_full(monkeypatch):
    monkeypatch.setattr(freshstack, "EMBED_TOKEN_LIMIT", 10)
    data, cfg = make_data(), make_cfg()
    sel = select_docs(data, cfg.datasets.docs, 7)
    built = build_docs_documents(sel, data, cfg, config_hash="h", tokenizer=CharTokenizer())
    assert built.embed_truncations == 4 and built.embed_tokens == 40
    assert len(built.docs[0].page_content) == 10
    assert built.docs[0].metadata["chunk_text"] == LONG


def test_oversize_chunk_text_is_shortened_flagged_and_counted(monkeypatch):
    monkeypatch.setattr(cosqa, "METADATA_LIMIT_BYTES", 900)
    data, cfg = make_data(), make_cfg()
    data.chunks["d1"]["text"] = "y" * 400
    sel = select_docs(data, cfg.datasets.docs, 7)
    built = build_docs_documents(sel, data, cfg, config_hash="h", tokenizer=CharTokenizer())
    flagged = [d for d in built.docs if d.metadata["truncated"]]
    assert len(flagged) == built.metadata_truncations >= 1
    assert len(built.docs) == len(sel.corpus)  # item kept
    assert len(flagged[0].metadata["chunk_text"]) < 400


# --- end to end -------------------------------------------------------------------


class FakeIndex:
    def __init__(self, stored):
        self.stored = stored

    def fetch(self, ids, namespace):
        ns = self.stored.get(namespace, {})
        return SimpleNamespace(
            vectors={
                i: SimpleNamespace(metadata={"dataset_config_hash": ns[i]}) for i in ids if i in ns
            }
        )


class FakeVectorStore:
    def __init__(self, log, stored):
        self.log, self.index = log, FakeIndex(stored)

    def delete(self, **kw):
        self.log.append("delete")

    def add_documents(self, docs, ids):
        self.log.append(f"add:{len(docs)}")


class FakeStore:
    def __init__(self, stored=None):
        self.log, self.stored = [], stored or {}

    def set_collection(self, name):
        self.log.append(f"collection:{name}")

    def create_collection(self, **kw):
        self.log.append("create")

    def check_compatible(self, model, metric):
        self.log.append("check")

    def get_store(self, namespace=None):
        return FakeVectorStore(self.log, self.stored)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(freshstack, "load_freshstack", lambda cache_dir: make_data())
    monkeypatch.setattr(freshstack, "Tokenizer", CharTokenizer)


def test_cost_line_is_printed_before_any_embedding_and_manifest_is_written(patched, tmp_path):
    store, lines = FakeStore(), []
    log = lambda msg: (lines.append(msg), store.log.append("cost-line"))  # noqa: E731
    res = ingest_freshstack(make_cfg(), store, manifest_path=tmp_path / "m.json", log=log)
    assert store.log.index("cost-line") < store.log.index("add:4")
    assert "4 chunks" in lines[0] and "3 queries dropped" in lines[0]
    assert (res.indexed, res.eval_queries, res.tune_queries) == (4, 2, 1)
    assert res.namespace.status == "rebuilt" and res.namespace.namespace == "docs"
    m = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert len(m["eval"]) == 2 and len(m["tune"]) == 1 and m["dropped_queries"]
    assert all(e["relevant"] for e in m["eval"] + m["tune"])


def test_estimate_over_the_limit_aborts_before_touching_pinecone(patched, tmp_path):
    store = FakeStore()
    with pytest.raises(ValueError, match="max-embed-tokens"):
        ingest_freshstack(
            make_cfg(),
            store,
            manifest_path=tmp_path / "m.json",
            max_embed_tokens=10,
            log=lambda m: None,
        )
    assert store.log == []


def test_current_namespace_is_skipped_and_force_rebuilds(patched, tmp_path):
    cfg = make_cfg()
    first = ingest_freshstack(cfg, FakeStore(), manifest_path=tmp_path / "m.json", log=print)
    stored = {"docs": dict.fromkeys(["d1", "d3", "d5", "d7"], first.config_hash)}
    store = FakeStore(stored)
    again = ingest_freshstack(cfg, store, manifest_path=tmp_path / "m.json", log=print)
    assert again.namespace.status == "skipped"
    assert not [e for e in store.log if e.startswith("add") or e == "delete"]
    forced = ingest_freshstack(
        cfg, FakeStore(stored), manifest_path=tmp_path / "m.json", force=True, log=print
    )
    assert forced.namespace.status == "rebuilt"
