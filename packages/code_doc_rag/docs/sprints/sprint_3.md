# Sprint 3 — Planner, Graph and Generate Mode (summary)

Sprint 3 of 4 · Estimate ≈ 4 h 30 min · Status: outline only; detailed tasks are written after Sprints 1 and 2 are complete.

## Goal

Add the closed-plan planner, the fixed LangGraph graph and generate mode with citation validation, so one command answers a request end to end.

**Runnable end state:** `ask` plans, retrieves, checks sufficiency and returns discover results, cited code, or an abstention; `generate` forces generate mode.

## Dependencies

Sprint 1: ingested namespaces, config, LLM factory.
Sprint 2: `Plan`, tools, context assembly, tuned thresholds, `AssistantResponse`, discover responder.

## Phases

1. Planner
2. Fixed LangGraph graph
3. Generate mode and validator
4. CLI, abstention and smoke runs

## Deliverables (summary)

- Planner, graph, generate responder, validator, generation support in `rag_core`
- `ask` and `generate` commands with traces
- Unit tests for planner rules, validator and abstention

## Acceptance (summary)

- Every smoke request yields a schema-valid plan; the fallback is tested
- Generate plans always include code
- Returned citations are always retrieved IDs; failures appear as warnings
- Weak evidence leads to abstention or a partial-grounding flag
