"""config.py: the shipped YAML loads, role resolution follows §9.1, bad configs are rejected."""

from pathlib import Path

import pytest
import yaml
from code_doc_rag.config import ROLES, Config, load_config
from pydantic import ValidationError

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "code_doc_rag.yaml"


def raw() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_shipped_config_loads():
    cfg = load_config(CONFIG_PATH)
    assert cfg.active_code_corpus.namespace == "code-desc"
    assert cfg.datasets.code.pool_size == 5000


def test_empty_role_uses_default():
    r = load_config(CONFIG_PATH).resolve_llm("planner")
    assert (r.provider, r.model, r.temperature) == ("openai", "gpt-4o-mini", 0)
    assert r.api_key_env == "OPENAI_API_KEY"


def test_override_resolves_to_ollama_with_provider_settings():
    data = raw()
    data["llm"]["roles"]["planner"] = {"provider": "ollama", "model": "qwen3:8b", "think": False}
    cfg = Config.model_validate(data)
    r = cfg.resolve_llm("planner")
    assert r.label() == "ollama:qwen3:8b"
    assert (r.base_url, r.num_ctx) == ("http://localhost:11434", 8192)
    assert r.factory_kwargs() == {"reasoning": False}
    assert cfg.resolve_llm("generator").label() == "openai:gpt-4o-mini"  # others unchanged
    assert set(cfg.role_models()) == set(ROLES)


def test_provider_switch_without_model_is_rejected():
    data = raw()
    data["llm"]["roles"]["describer"] = {"provider": "ollama"}
    with pytest.raises(ValidationError, match="must also set a model"):
        Config.model_validate(data)


def test_api_key_comes_from_env_only(monkeypatch):
    r = load_config(CONFIG_PATH).resolve_llm("planner")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        r.factory_config()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert r.factory_config()["api_key"] == "sk-test"
    assert "sk-test" not in repr(r)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["embedding"].update(dimension=768), "produces 1536"),
        (lambda d: d["corpora"]["docs"].update(namespace="code-raw"), "unique"),
        (lambda d: d["corpora"]["docs"].update(threshold=1.5), "less than or equal to 1"),
        (lambda d: d["datasets"]["code"].update(tune_split="test"), "must differ"),
        (lambda d: d["datasets"]["code"].update(pool_size=100), "at least one relevant"),
        (lambda d: d.update(code_active="docs"), "code_desc"),
        (lambda d: d["llm"].update(typo_key=1), "Extra inputs"),
        (lambda d: d["corpora"].pop("code_raw"), "missing"),
    ],
)
def test_invalid_configs_are_rejected(mutate, message):
    data = raw()
    mutate(data)
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(data)
