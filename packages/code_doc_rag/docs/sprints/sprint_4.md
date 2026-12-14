# Sprint 4 — Agent Baseline, Evaluation and Demo (summary)

Sprint 4 of 4 · Estimate ≈ 5 h · Status: outline only; detailed tasks are written after Sprints 1–3 are complete.

## Goal

Build the tool-calling agent baseline, the labeled evaluation sets and runners, the results report, and a demo reproducible from a clean clone.

**Runnable end state:** `eval all` runs retrieval, routing (planner vs. agent), generation and abstention evaluations into one results folder; `demo-day2` runs the final demo.

## Dependencies

Sprint 1: retrieval runner and metrics. Sprint 2: tools and thresholds. Sprint 3: planner, graph, generate mode and validator.

## Phases

1. Evaluation datasets (written before looking at router outputs)
2. Agent baseline
3. Evaluation runners
4. README, demo and clean-clone check

## Deliverables (summary)

- Agent baseline, routing, generation and abstention runners, three labeled datasets
- Results folder and README with limitations
- `demo-day1` and `demo-day2` targets

## Acceptance (summary)

- Design §12 criteria hold: reproducible retrieval numbers, identical pools for both code representations, schema-valid plans, planner-vs-agent comparison, 100% citation validity, index check tested, clean-clone demos
- Results are reported as measured, including if the baseline wins
