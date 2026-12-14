# CLAUDE.md — RAG pipeline monorepo

`rag_core` is a corpus-agnostic RAG engine; two apps build on it —
`aws_mlops_support_agent` and `rag_bench_eval`. Third app `code_doc_rag` is in development phase to be build on `rag_core`

## Rules
- Do only the current task or list of tasks instructed. No refactoring unrelated code. Done → stop, summarize.
- Plan first: explain approach + key concepts, WAIT for approval before coding.
- Simple, readable code. Short "why it works" note after; If ambiguous, ask — don't guess.
- No new dependencies without asking.

## Git
- Only perform Git actions when explicitly instructed.
- If asked to "git add and write a commit message", stage the relevant files (`git add`) and provide a concise, descriptive commit message.
- Commit message start with Sprint number. Ex. [Sprint-2.3]
- Commit message should be in point format instead of full paragraph. 
- **Do not create a Git commit (`git commit`)**. The developer will review and commit manually.

## Documentation

- Write Google-style docstrings for every module, class, and public function/method.
- Class docstrings: purpose, responsibility, and how it fits into the overall architecture.
- Function/method docstrings: purpose, arguments, return values, and side effects (if any).
- Add concise comments only for non-obvious logic or design decisions; explain **why**, not **what**.
- Keep documentation updated with code changes.

## Safety
Secrets only from env vars; `.env` gitignored; never print/commit key values.

## Testing
- After completing each phase, add pytest tests for it under `packages/code_doc_rag/tests/` and run them with `uv run pytest`.
- All tests (including earlier phases) must pass before the phase is considered done.
- Report the test command and result in the execution log.

## Task Execution Summary
After completing each task phase, create a brief execution summary by creating/updating packages/code_doc_rag/docs/execution_logs/sprint_N.md:

- What was implemented or changed.
- How the task was completed (approach, key decisions, and implementation details).
- Any files modified or created.
- Any challenges, ambiguity, assumptions, or limitations encountered.
- Any CLI commands to test and run current phase.
- Keep the summary concise and focused on helping the developer understand the completed work and current project state.
