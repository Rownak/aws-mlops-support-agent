"""§7 models: the contracts other modules build on."""

import pytest
from code_doc_rag.models import AssistantResponse, Evidence, GenerateOutput
from code_doc_rag.plan import Plan
from pydantic import ValidationError


def test_evidence_defaults_and_required_fields():
    e = Evidence(doc_id="d1", source="code", corpus="cosqa", score=0.8, text="def f(): ...")
    assert (e.title, e.uri, e.description, e.metadata) == (None, None, None, {})
    with pytest.raises(ValidationError):
        Evidence(doc_id="d1", source="web", corpus="cosqa", score=0.8, text="x")  # bad source


def test_defaults_are_not_shared_between_instances():
    a = Evidence(doc_id="a", source="docs", corpus="c", score=0.1, text="t")
    b = Evidence(doc_id="b", source="docs", corpus="c", score=0.1, text="t")
    a.metadata["k"] = 1
    assert b.metadata == {}


def test_assistant_response_round_trips():
    resp = AssistantResponse(
        plan=Plan(mode="generate", sources=["code"], search_query="q", rationale="r"),
        mode="generate",
        generate=GenerateOutput(
            code="x = 1", explanation="e", citations=["S1"], partially_grounded=False
        ),
        abstained=False,
        evidence=[],
    )
    assert AssistantResponse.model_validate_json(resp.model_dump_json()) == resp
