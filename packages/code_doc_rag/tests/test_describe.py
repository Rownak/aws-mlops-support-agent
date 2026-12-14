"""ingest/describe.py: prompt, cache key, JSONL cache, retries, skipping failures, concurrency."""

import asyncio
from types import SimpleNamespace

import pytest
from code_doc_rag.ingest.describe import (
    DescriptionCache,
    build_prompt,
    cache_key,
    describe_all,
)

LABEL = "openai:gpt-4o-mini"


def reply(text: str, tokens_in: int = 10, tokens_out: int = 5):
    return SimpleNamespace(
        content=text, usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out}
    )


class FakeLLM:
    """Replies per code snippet; `script[code]` is a list of outcomes (str or Exception)."""

    def __init__(self, script=None):
        self.script = script or {}
        self.calls: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def ainvoke(self, prompt: str):
        self.calls.append(prompt)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)  # let other tasks start, so concurrency is observable
            code = prompt.split("Code:\n", 1)[1]
            outcomes = self.script.get(code)
            if not outcomes:
                return reply(f"does {code}")
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return reply(outcome)
        finally:
            self.in_flight -= 1


async def no_sleep(_s: float) -> None:
    return None


def run(codes, llm, cache, **kw):
    kw.setdefault("sleep", no_sleep)
    return asyncio.run(
        describe_all(codes, llm, prompt_version="v1", model_label=LABEL, cache=cache, **kw)
    )


def test_prompt_contains_code_only_and_unknown_version_fails():
    p = build_prompt("def f(): pass", "v1")
    assert "def f(): pass" in p
    with pytest.raises(ValueError, match="unknown prompt_version"):
        build_prompt("x", "v99")


def test_cache_key_depends_on_code_prompt_version_and_model():
    base = cache_key("code", "v1", LABEL)
    assert base == cache_key("code", "v1", LABEL)
    assert (
        len(
            {
                base,
                cache_key("code2", "v1", LABEL),
                cache_key("code", "v2", LABEL),
                cache_key("code", "v1", "ollama:qwen"),
            }
        )
        == 4
    )
    # NUL separator: moving text across the boundary must not collide
    assert cache_key("a", "bv1", LABEL) != cache_key("ab", "v1", LABEL)


def test_cache_persists_and_last_record_wins(tmp_path):
    path = tmp_path / "sub" / "d.jsonl"
    c = DescriptionCache(path)
    c.put("k1", "first", model=LABEL)
    c.put("k1", "second")
    c.put("k2", "other")
    again = DescriptionCache(path)
    assert (again.get("k1"), again.get("k2"), again.get("nope")) == ("second", "other", None)
    assert len(again) == 2


def test_describe_all_caches_so_a_rerun_makes_no_calls(tmp_path):
    path = tmp_path / "d.jsonl"
    codes = {"a": "code A", "b": "code B"}
    llm = FakeLLM()
    first = run(codes, llm, DescriptionCache(path))
    assert first.descriptions == {"a": "does code A", "b": "does code B"}
    assert (first.calls, first.cache_hits, first.failed) == (2, 0, {})
    assert (first.input_tokens, first.output_tokens) == (20, 10)

    llm2 = FakeLLM()
    second = run(codes, llm2, DescriptionCache(path))
    assert llm2.calls == []
    assert (second.calls, second.cache_hits) == (0, 2)
    assert second.descriptions == first.descriptions


def test_changed_prompt_version_or_model_is_a_cache_miss(tmp_path):
    cache = DescriptionCache(tmp_path / "d.jsonl")
    run({"a": "code A"}, FakeLLM(), cache)
    llm = FakeLLM()
    asyncio.run(
        describe_all(
            {"a": "code A"},
            llm,
            prompt_version="v1",
            model_label="ollama:qwen",
            cache=cache,
            sleep=no_sleep,
        )
    )
    assert len(llm.calls) == 1


def test_retries_with_exponential_backoff_then_succeeds(tmp_path):
    waits: list[float] = []

    async def record(s: float) -> None:
        waits.append(s)

    llm = FakeLLM({"code A": [RuntimeError("429"), RuntimeError("429"), "ok now"]})
    res = run(
        {"a": "code A"},
        llm,
        DescriptionCache(tmp_path / "d.jsonl"),
        sleep=record,
        backoff_s=1.0,
        max_retries=3,
    )
    assert res.descriptions == {"a": "ok now"}
    assert waits == [1.0, 2.0]
    assert res.calls == 1  # only the successful call is counted as a call with usage


def test_failure_is_skipped_and_counted_without_stopping_others(tmp_path):
    path = tmp_path / "d.jsonl"
    llm = FakeLLM({"bad": [RuntimeError("boom")] * 4})
    res = run({"a": "good", "b": "bad"}, llm, DescriptionCache(path), max_retries=3)
    assert res.descriptions == {"a": "does good"}
    assert list(res.failed) == ["b"] and "boom" in res.failed["b"]
    assert DescriptionCache(path).get(cache_key("bad", "v1", LABEL)) is None  # failure not cached


def test_empty_reply_counts_as_failure(tmp_path):
    llm = FakeLLM({"code A": ["   ", "   "]})
    res = run({"a": "code A"}, llm, DescriptionCache(tmp_path / "d.jsonl"), max_retries=1)
    assert res.failed.keys() == {"a"} and "empty" in res.failed["a"]


def test_concurrency_limit_is_respected(tmp_path):
    llm = FakeLLM()
    codes = {str(i): f"code {i}" for i in range(20)}
    res = run(codes, llm, DescriptionCache(tmp_path / "d.jsonl"), concurrency=3)
    assert len(res.descriptions) == 20
    assert 1 < llm.max_in_flight <= 3
