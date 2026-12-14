"""PineconeStore additions for code_doc_rag (design §4.1/§4.3): namespace, cosine, compat check.

The Pinecone client and LangChain store are replaced with recorders, so nothing here
touches the network.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from rag_core.vectorstores.pinecone_store import PineconeStore


class _FakeClient:
    def __init__(self, info=None, exists=True):
        self.info = info
        self.exists = exists
        self.created = None

    def has_index(self, name):
        return self.exists

    def describe_index(self, name):
        return self.info

    def create_index(self, **kwargs):
        self.created = kwargs


class _FakeEmbedding:
    def embed_query(self, text):
        return [0.0] * 8


def _store(client):
    store = PineconeStore.__new__(PineconeStore)  # skip __init__: no real Pinecone client
    store.client = client
    store.embedding = _FakeEmbedding()
    store.collection_name = "idx"
    store.config = {}
    store.is_local = False
    store._index = lambda name=None: "INDEX"
    return store


@pytest.fixture
def recorded_vectorstore(monkeypatch):
    calls = []

    class _Recorder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr("langchain_pinecone.PineconeVectorStore", _Recorder)
    return calls


# --- get_store(namespace) -------------------------------------------------------


def test_get_store_without_namespace_passes_exactly_the_old_kwargs(recorded_vectorstore):
    store = _store(_FakeClient())

    store.get_store()

    assert recorded_vectorstore == [{"index": "INDEX", "embedding": store.embedding}]


def test_get_store_with_namespace_passes_it_through(recorded_vectorstore):
    _store(_FakeClient()).get_store(namespace="code-desc")

    assert recorded_vectorstore[0]["namespace"] == "code-desc"


def test_use_sparse_is_still_the_first_positional_argument(recorded_vectorstore):
    # An existing caller passing use_sparse positionally must not hit `namespace`.
    store = _store(_FakeClient(info=SimpleNamespace(metric="dotproduct")))

    store.get_store(True)

    assert "namespace" not in recorded_vectorstore[0]


# --- create_collection ----------------------------------------------------------


def test_create_collection_dense_only_is_cosine_and_default_is_dotproduct():
    dense = _FakeClient(exists=False)
    _store(dense).create_collection(use_sparse=False)
    assert dense.created["metric"] == "cosine"

    default = _FakeClient(exists=False)
    _store(default).create_collection()
    assert default.created["metric"] == "dotproduct"


# --- check_compatible -----------------------------------------------------------

_OK = SimpleNamespace(dimension=1536, metric="cosine")


def test_check_compatible_passes_on_matching_index():
    _store(_FakeClient(info=_OK)).check_compatible("text-embedding-3-small", "cosine")


def test_check_compatible_raises_on_dimension_mismatch():
    info = SimpleNamespace(dimension=768, metric="cosine")
    with pytest.raises(ValueError, match="dimension 768"):
        _store(_FakeClient(info=info)).check_compatible("text-embedding-3-small", "cosine")


def test_check_compatible_raises_on_metric_mismatch():
    info = SimpleNamespace(dimension=1536, metric="dotproduct")
    with pytest.raises(ValueError, match="metric 'dotproduct'"):
        _store(_FakeClient(info=info)).check_compatible("text-embedding-3-small", "cosine")


def test_check_compatible_raises_on_unknown_model_and_missing_index():
    with pytest.raises(ValueError, match="Unknown embedding model"):
        _store(_FakeClient(info=_OK)).check_compatible("made-up-model", "cosine")
    with pytest.raises(ValueError, match="does not exist"):
        _store(_FakeClient(exists=False)).check_compatible("text-embedding-3-small", "cosine")


def test_nothing_in_rag_core_calls_check_compatible():
    """It is opt-in for code_doc_rag; RagCore construction (and every other
    existing path) must never call it, or the AWS agent's startup would change."""
    src = Path(__file__).resolve().parents[1] / "src" / "rag_core"
    callers = []
    for path in src.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name == "check_compatible":
                    callers.append(str(path.relative_to(src)))
    assert callers == []
