"""Plan schema (design §6.1). The rules enforced after planning arrive in Sprint 3."""

from typing import Literal

from pydantic import BaseModel


class Plan(BaseModel):
    mode: Literal["discover", "generate"]
    sources: list[Literal["code", "docs"]]  # non-empty (an empty list is repaired later)
    search_query: str  # retrieval-friendly restatement
    rationale: str  # one line, logged and not shown to the user
