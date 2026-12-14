"""Async description generation for the `code-desc` corpus (design §5.2).

Each code item gets a 1-3 sentence natural-language description, which is what `code-desc`
embeds. The input is the code only: no queries and no examples from the test split, so
the descriptions cannot leak the answers.

Descriptions are cached in a JSONL file keyed by
``sha256(code + prompt_version + provider:model)``. A rerun with the same prompt and model
makes no API call, and changing either one produces new keys instead of stale hits.
"""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# One entry per prompt version. Never edit a released version: add `v2` instead, so old cache
# entries keep meaning what their key says.
PROMPTS = {
    "v1": (
        "Describe what the following code does in 1 to 3 sentences of plain English. "
        "Start directly with a verb or with the thing being described, for example "
        "'Returns the ...', 'Sorts a list of ...' or 'A callback that ...'. Never begin with "
        "'The code', 'This code', 'The function' or 'This function'. Mention what it takes "
        "as input, what it returns or changes, and its purpose, so that someone could find "
        "it by describing the task. Do not quote the code and do not use markdown.\n\n"
        "Code:\n{code}"
    ),
}


def build_prompt(code: str, prompt_version: str) -> str:
    """Fill the prompt template of `prompt_version` with `code`.

    Args:
        code: Source code of one corpus item.
        prompt_version: Key into `PROMPTS`, e.g. ``"v1"``.

    Returns:
        The full prompt string.

    Raises:
        ValueError: If `prompt_version` is unknown.
    """
    if prompt_version not in PROMPTS:
        raise ValueError(f"unknown prompt_version {prompt_version!r}; known: {sorted(PROMPTS)}")
    return PROMPTS[prompt_version].format(code=code)


def cache_key(code: str, prompt_version: str, model_label: str) -> str:
    """sha256 over the code, the prompt version and ``provider:model`` (design §9.1).

    The parts are joined with a NUL byte so no two different triples can concatenate to the
    same string.
    """
    raw = "\x00".join([code, prompt_version, model_label])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DescriptionCache:
    """Append-only JSONL file of ``{"key", "description", ...}`` records.

    Append-only means a crash mid-run loses nothing already written, and a later run resumes
    from where it stopped. If a key appears twice the last record wins.
    """

    def __init__(self, path: str | Path):
        """Load existing records (if the file exists).

        Args:
            path: JSONL file; its folder is created on first write.
        """
        self.path = Path(path)
        self._records: dict[str, str] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._records[rec["key"]] = rec["description"]

    def __len__(self) -> int:
        return len(self._records)

    def get(self, key: str) -> str | None:
        """Return the cached description, or None on a miss."""
        return self._records.get(key)

    def put(self, key: str, description: str, **info: str) -> None:
        """Remember `description` and append it to the file straight away.

        Args:
            key: Result of `cache_key`.
            description: The generated text.
            **info: Extra fields written for humans reading the file (model, prompt_version).
        """
        self._records[key] = description
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "description": description, **info}) + "\n")


@dataclass
class DescribeResult:
    """Outcome of `describe_all`.

    Attributes:
        descriptions: ``doc_id -> description`` for every item that succeeded (or was cached).
        failed: ``doc_id -> last error`` for items that exhausted their retries.
        cache_hits: Items served from the cache without an API call.
        calls: Successful API calls made in this run.
        input_tokens: Prompt tokens used by those calls (0 if the model reports none).
        output_tokens: Completion tokens used by those calls.
    """

    descriptions: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    cache_hits: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


async def describe_all(
    codes: Mapping[str, str],
    llm: Any,
    *,
    prompt_version: str,
    model_label: str,
    cache: DescriptionCache,
    concurrency: int = 8,
    max_retries: int = 3,
    backoff_s: float = 1.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> DescribeResult:
    """Describe every item in `codes`, skipping cached ones.

    Args:
        codes: ``doc_id -> code``.
        llm: A LangChain chat model (anything with ``async ainvoke(prompt) -> message``).
        prompt_version: Key into `PROMPTS`.
        model_label: ``provider:model``, part of the cache key.
        cache: Where results are read from and appended to.
        concurrency: Maximum requests in flight at once.
        max_retries: Extra attempts after the first failure of one item.
        backoff_s: Wait before retry n is ``backoff_s * 2**n`` seconds.
        sleep: Injected so tests do not really wait.

    Returns:
        A `DescribeResult`. A failing item never stops the others; it lands in ``failed``.

    Side effects:
        Appends each new description to the cache file as soon as it arrives.
    """
    result = DescribeResult()
    semaphore = asyncio.Semaphore(concurrency)

    async def one(doc_id: str, code: str) -> None:
        key = cache_key(code, prompt_version, model_label)
        cached = cache.get(key)
        if cached is not None:
            result.descriptions[doc_id] = cached
            result.cache_hits += 1
            return

        prompt = build_prompt(code, prompt_version)
        last_error = ""
        for attempt in range(max_retries + 1):
            try:
                async with semaphore:
                    message = await llm.ainvoke(prompt)
                text = _text_of(message)
                if not text:
                    raise ValueError("empty description")
            except Exception as e:  # noqa: BLE001 - any API/parse error is retried the same way
                last_error = f"{type(e).__name__}: {e}"
                if attempt < max_retries:
                    await sleep(backoff_s * 2**attempt)
                continue
            usage = getattr(message, "usage_metadata", None) or {}
            result.calls += 1
            result.input_tokens += usage.get("input_tokens", 0)
            result.output_tokens += usage.get("output_tokens", 0)
            result.descriptions[doc_id] = text
            cache.put(key, text, model=model_label, prompt_version=prompt_version)
            return
        logger.warning("description failed for %s: %s", doc_id, last_error)
        result.failed[doc_id] = last_error

    await asyncio.gather(*(one(doc_id, code) for doc_id, code in codes.items()))
    return result


def _text_of(message: Any) -> str:
    """The reply text of a chat message (or a plain string), stripped."""
    content = getattr(message, "content", message)
    return content.strip() if isinstance(content, str) else ""
