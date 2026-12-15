"""ingest/report.py and cli.py: report contents, carry-over, preflight, exit codes."""

import json
from pathlib import Path

import pytest
from code_doc_rag import cli
from code_doc_rag.config import load_config
from code_doc_rag.ingest.cosqa import CosqaIngestResult
from code_doc_rag.ingest.freshstack import DocsIngestResult
from code_doc_rag.ingest.namespaces import NamespaceOutcome
from code_doc_rag.ingest.report import (
    build_report,
    description_cost_usd,
    render_markdown,
    write_report,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "code_doc_rag.yaml"


def code_result():
    return CosqaIngestResult(
        config_hash="h1",
        pool_size=5000,
        indexed=4999,
        left_out=["c9"],
        dropped_queries=["q1"],
        embed_truncations=0,
        metadata_truncations=(1, 2),
        description_calls=4999,
        description_cache_hits=0,
        description_input_tokens=1_000_000,
        description_output_tokens=500_000,
        namespaces=[
            NamespaceOutcome("code-desc", "rebuilt", 4999, "aa"),
            NamespaceOutcome("code-raw", "skipped", 4999, "bb"),
        ],
        manifest_path="m1.json",
    )


def docs_result():
    return DocsIngestResult(
        config_hash="h1",
        n_doc_chunks=13631,
        indexed=13631,
        eval_queries=100,
        tune_queries=50,
        dropped_queries=["a", "b"],
        embed_truncations=0,
        metadata_truncations=3,
        embed_tokens=14_000_000,
        estimated_usd=0.28,
        namespace=NamespaceOutcome("docs", "rebuilt", 13631, "cc"),
        manifest_path="m2.json",
    )


def test_description_cost_is_computed_for_known_models_only():
    assert description_cost_usd("openai:gpt-4o-mini", 1_000_000, 500_000) == pytest.approx(0.45)
    assert description_cost_usd("ollama:qwen", 10, 10) is None


def test_report_has_everything_section_5_4_asks_for():
    cfg = load_config(CONFIG_PATH)
    r = build_report(cfg, code_result(), docs_result())
    c, d = r["code"], r["docs"]
    assert c["left_out_items"] == ["c9"] and c["dropped_queries"] == ["q1"]
    assert c["metadata_truncations"] == {"code-desc": 1, "code-raw": 2}
    assert c["descriptions"]["estimated_usd"] == pytest.approx(0.45)
    assert [n["status"] for n in c["namespaces"]] == ["rebuilt", "skipped"]
    assert c["namespaces"][0]["content_hash"] == "aa" and c["dataset_config_hash"] == "h1"
    assert d["docs_chunks"] == 13631 and len(d["dropped_queries"]) == 2
    assert d["metadata_truncations"] == 3 and d["estimated_embedding_usd"] == 0.28
    assert r["role_models"]["describer"] == "openai:gpt-4o-mini"
    md = render_markdown(r)
    assert "skipped" in md and "FreshStack" in md and "`cc`" in md


def test_partial_run_keeps_the_other_section_from_the_previous_report(tmp_path):
    cfg = load_config(CONFIG_PATH)
    write_report(build_report(cfg, code_result(), docs_result()), tmp_path)
    j, _ = write_report(build_report(cfg, None, docs_result()), tmp_path)  # --only docs
    saved = json.loads(j.read_text(encoding="utf-8"))
    assert saved["code"]["pool_size"] == 5000 and saved["docs"] is not None


def test_preflight_names_the_missing_variable_but_never_a_value():
    cfg = load_config(CONFIG_PATH)
    with pytest.raises(RuntimeError) as e:
        cli.preflight(cfg, {"OPENAI_API_KEY": "sk-secret"})
    assert "PINECONE_API_KEY" in str(e.value) and "sk-secret" not in str(e.value)
    cli.preflight(cfg, {"OPENAI_API_KEY": "a", "PINECONE_API_KEY": "b"})


def test_main_exits_2_with_one_line_when_a_key_is_missing(monkeypatch, capsys):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)  # don't read a real .env
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["ingest", "--config", str(CONFIG_PATH)])
    assert e.value.code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_parser_flags():
    a = cli.build_parser().parse_args(["ingest", "--only", "docs", "--force"])
    assert (a.only, a.force, a.max_embed_tokens) == ("docs", True, None)


def test_run_ingest_checks_the_index_first_and_honours_only(monkeypatch, tmp_path):
    import code_doc_rag.ingest.cosqa as cosqa_mod
    import code_doc_rag.ingest.freshstack as fs_mod

    calls = []
    monkeypatch.setattr(
        cosqa_mod, "ingest_cosqa", lambda *a, **k: calls.append("code") or code_result()
    )
    monkeypatch.setattr(
        fs_mod, "ingest_freshstack", lambda *a, **k: calls.append("docs") or docs_result()
    )

    class Store:
        def create_collection(self, **kw):
            calls.append("create")

        def check_compatible(self, model, metric):
            calls.append("check")

    cfg = load_config(CONFIG_PATH)
    args = cli.build_parser().parse_args(["ingest", "--only", "docs", "--out-dir", str(tmp_path)])
    cli.run_ingest(args, cfg, llm=None, store=Store())
    assert calls == ["create", "check", "docs"]
    assert (tmp_path / "ingestion_report.md").exists()

    class Bad(Store):
        def check_compatible(self, model, metric):
            raise ValueError("dimension mismatch")

    calls.clear()
    args = cli.build_parser().parse_args(["ingest", "--out-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="dimension"):
        cli.run_ingest(args, cfg, llm=None, store=Bad())
    assert "code" not in calls and "docs" not in calls  # nothing ran, no spend
