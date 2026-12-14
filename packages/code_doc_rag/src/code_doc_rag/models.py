"""Data models and tool contracts (design §7)."""

from typing import Literal

from pydantic import BaseModel

from code_doc_rag.plan import Plan

Source = Literal["code", "docs"]


class SearchInput(BaseModel):
    query: str
    k: int = 5


class Evidence(BaseModel):
    """One retrieved item, built from rag_core's `SearchResult`."""

    doc_id: str
    source: Source
    corpus: str  # "cosqa" | "freshstack-langchain"
    score: float  # normalized [0, 1] relevance (cosine mapped as (raw+1)/2), not raw cosine
    title: str | None = None
    uri: str | None = None  # FreshStack file path / URL; None for CosQA
    text: str  # code or chunk text (from Pinecone metadata)
    description: str | None = None  # code-desc only
    metadata: dict = {}


class SearchOutput(BaseModel):
    results: list[Evidence]
    namespace: str
    strong: bool  # sufficiency for this source


class DiscoverItem(BaseModel):
    ref: str  # "S1"
    doc_id: str
    source: str
    uri: str | None = None
    summary: str  # LLM-written, one line
    low_confidence: bool


class GenerateOutput(BaseModel):
    code: str
    explanation: str
    citations: list[str]  # ["S1", "S3"]
    partially_grounded: bool
    warnings: list[str] = []  # validator findings


class AssistantResponse(BaseModel):
    plan: Plan
    mode: str
    discover: list[DiscoverItem] | None = None
    generate: GenerateOutput | None = None
    abstained: bool
    evidence: list[Evidence]
    trace_id: str | None = None  # LangSmith
