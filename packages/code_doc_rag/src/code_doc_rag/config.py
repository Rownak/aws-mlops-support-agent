"""Load and validate the YAML config (design.md §9.1 main config, §9.2 dataset sizes).

Secrets are never stored in the config: an LLM role resolves to provider + model +
parameters, and the API key is read from the environment only when a client is built.
"""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rag_core.vectorstores.pinecone_store import EMBEDDING_DIMENSIONS

ROLES = ("planner", "describer", "summarizer", "generator", "agent")
Role = Literal["planner", "describer", "summarizer", "generator", "agent"]


class _Strict(BaseModel):
    """Unknown keys are errors, so a typo in the YAML can't silently do nothing."""

    model_config = ConfigDict(extra="forbid")


# --- §9.1: LLM roles -------------------------------------------------------------


class LLMSettings(_Strict):
    provider: Literal["openai", "ollama"]
    model: str
    temperature: float = 0
    think: bool | None = None  # Qwen3 on Ollama: false is required for structured output


class LLMRoleOverride(_Strict):
    """Every field optional: an empty `{}` means "use the default"."""

    provider: Literal["openai", "ollama"] | None = None
    model: str | None = None
    temperature: float | None = None
    think: bool | None = None


class OpenAIProvider(_Strict):
    api_key_env: str = "OPENAI_API_KEY"


class OllamaProvider(_Strict):
    base_url: str = "http://localhost:11434"
    num_ctx: int = Field(8192, gt=0)
    concurrency: int = Field(2, gt=0)


class Providers(_Strict):
    openai: OpenAIProvider = OpenAIProvider()
    ollama: OllamaProvider = OllamaProvider()


class LLMSection(_Strict):
    default: LLMSettings
    roles: dict[Role, LLMRoleOverride] = {}
    providers: Providers = Providers()


class ResolvedLLM(_Strict):
    """One role resolved to everything needed to build a client. Holds no secret."""

    role: str
    provider: Literal["openai", "ollama"]
    model: str
    temperature: float
    think: bool | None = None
    base_url: str | None = None  # ollama
    num_ctx: int | None = None  # ollama
    concurrency: int | None = None  # ollama
    api_key_env: str | None = None  # openai

    def label(self) -> str:
        """`provider:model`, written into every eval result and cache key (§9.1)."""
        return f"{self.provider}:{self.model}"

    def factory_config(self) -> dict[str, Any]:
        """The dict `rag_core.llm.factory.get_llm` takes. Reads the API key from the env here."""
        cfg: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
        }
        if self.provider == "openai":
            key = os.environ.get(self.api_key_env or "")
            if not key:
                raise RuntimeError(f"Environment variable {self.api_key_env} is not set")
            cfg["api_key"] = key
        else:
            cfg["base_url"] = self.base_url
            cfg["num_ctx"] = self.num_ctx
        return cfg

    def factory_kwargs(self) -> dict[str, Any]:
        """Extra constructor kwargs for `get_llm` (the factory passes them straight through)."""
        if self.provider == "ollama" and self.think is not None:
            return {"reasoning": self.think}
        return {}


# --- §9.1: the rest --------------------------------------------------------------


class EmbeddingSection(_Strict):
    provider: Literal["openai"] = "openai"
    model: str
    dimension: int = Field(gt=0)
    metric: Literal["cosine"] = "cosine"

    @model_validator(mode="after")
    def _dimension_matches_model(self):
        known = EMBEDDING_DIMENSIONS.get(self.model)
        if known is not None and known != self.dimension:
            raise ValueError(
                f"embedding.dimension={self.dimension} but {self.model} produces {known}"
            )
        return self


class VectorStoreSection(_Strict):
    provider: Literal["pinecone"] = "pinecone"
    index: str


class CorpusSection(_Strict):
    namespace: str
    embed_field: str
    payload_fields: list[str]
    k: int = Field(5, gt=0)
    threshold: float = Field(0.0, ge=0.0, le=1.0)  # normalized [0, 1] score scale
    context_budget_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def _embedded_text_is_stored(self):
        # Retrieval reads the text back from the payload, so it must be stored there (§5.1).
        if self.embed_field not in self.payload_fields:
            raise ValueError(f"embed_field {self.embed_field!r} must be in payload_fields")
        return self


class DescriptionGen(_Strict):
    prompt_version: str
    cache_path: str


class Generation(_Strict):
    max_validator_retries: int = Field(1, ge=0)


class Router(_Strict):
    type: Literal["planner", "agent"] = "planner"


class Runtime(_Strict):
    timeout_s: float = Field(30, gt=0)
    retries: int = Field(2, ge=0)


# --- §9.2: dataset sizes -------------------------------------------------------


class CodeDataset(_Strict):
    name: Literal["cosqa"]
    eval_split: str
    tune_split: str
    n_queries: int = Field(gt=0)
    pool_size: int = Field(gt=0)
    tune_n_queries: int = Field(gt=0)

    @model_validator(mode="after")
    def _valid(self):
        if self.eval_split == self.tune_split:
            raise ValueError("eval_split and tune_split must differ (design §9.2 rule 4)")
        if self.pool_size < self.n_queries:
            raise ValueError("pool_size must hold at least one relevant item per eval query")
        return self


class DocsDataset(_Strict):
    name: Literal["freshstack-langchain"]
    n_queries: int = Field(gt=0)
    tune_n_queries: int = Field(gt=0)
    max_corpus_chunks: int | None = Field(None, gt=0)


class DatasetsSection(_Strict):
    seed: int
    code: CodeDataset
    docs: DocsDataset


class Config(_Strict):
    llm: LLMSection
    embedding: EmbeddingSection
    vector_store: VectorStoreSection
    code_active: Literal["code_desc", "code_raw"]
    corpora: dict[Literal["code_desc", "code_raw", "docs"], CorpusSection]
    description_gen: DescriptionGen
    generation: Generation = Generation()
    router: Router = Router()
    runtime: Runtime = Runtime()
    datasets: DatasetsSection

    @model_validator(mode="after")
    def _cross_checks(self):
        missing = {"code_desc", "code_raw", "docs"} - set(self.corpora)
        if missing:
            raise ValueError(f"corpora is missing: {sorted(missing)}")
        namespaces = [c.namespace for c in self.corpora.values()]
        if len(set(namespaces)) != len(namespaces):
            raise ValueError(f"corpus namespaces must be unique, got {namespaces}")
        for role in self.llm.roles:
            self.resolve_llm(role)  # fail at load time, not at first use
        return self

    def resolve_llm(self, role: str) -> ResolvedLLM:
        """Role override fields win over `llm.default`; unset fields fall back to it."""
        if role not in ROLES:
            raise ValueError(f"unknown LLM role {role!r}; valid roles: {ROLES}")
        merged = self.llm.default.model_dump()
        override = self.llm.roles.get(role)
        if override is not None:
            merged.update(override.model_dump(exclude_none=True))
        # An override that switches provider but not model would pair e.g. "gpt-4o-mini" with
        # Ollama; require the model to be named explicitly in that case.
        if (
            override is not None
            and override.provider
            and override.provider != self.llm.default.provider
            and not override.model
        ):
            raise ValueError(f"role {role!r} changes provider, so it must also set a model")
        resolved = ResolvedLLM(role=role, **merged)
        if resolved.provider == "openai":
            resolved.api_key_env = self.llm.providers.openai.api_key_env
        else:
            p = self.llm.providers.ollama
            resolved.base_url, resolved.num_ctx, resolved.concurrency = (
                p.base_url,
                p.num_ctx,
                p.concurrency,
            )
        return resolved

    def role_models(self) -> dict[str, str]:
        """Role -> `provider:model`; printed with every results table (design §11)."""
        return {r: self.resolve_llm(r).label() for r in ROLES}

    @property
    def active_code_corpus(self) -> CorpusSection:
        return self.corpora[self.code_active]


def load_config(path: str | Path) -> Config:
    """Read the YAML at `path` and validate it; raises pydantic.ValidationError if invalid."""
    with open(path, encoding="utf-8") as f:
        return Config.model_validate(yaml.safe_load(f))
