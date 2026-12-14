# Sprint 2 — Retrieval Tools and Discover Mode (summary)

Sprint 2 of 4 · Estimate ≈ 3 h 30 min · Status: outline only; detailed tasks are written after Sprint 1 is complete.

## Goal

Turn the indexed corpora into retrieval tools and a working discover mode, with per-source thresholds set on the tuning splits.

**Runnable end state:** `discover` returns ranked results with IDs and summaries, the `code-raw` baseline can be shown alongside, and `eval retrieval` reproduces the day-1 table.

## Dependencies

Sprint 1: namespaces, docstore, `Evidence`, config and LLM factory, retrieval metrics.

## Phases

1. Plan schema and retrieval tools
2. Context assembly, sufficiency and threshold tuning
3. Discover mode and CLI
4. Day-1 results and demo

## Deliverables (summary)

- Tools, assembly, sufficiency, discover responder, `tune` and `discover` commands
- Tuned thresholds recorded in config
- Day-1 results table and `demo-day1`

## Acceptance (summary)

- Discover output matches stored metadata; the LLM writes only summaries
- Thresholds come from tuning splits only
- One unavailable source produces a warning, not a crash
