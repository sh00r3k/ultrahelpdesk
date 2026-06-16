# ADR-0005 — Offline eval harness (deterministic, with an LLM-judge path)

Status: Accepted · Date: 2026-06-13

## Context

We need a regression gate for answer quality / retrieval that runs in CI without
a live model and without flaking.

## Decision

Ship a golden set (`eval/golden.jsonl`, ~15–30 cases) and a runner
(`eval/run.py`) that scores deterministic, retrieval-grounded metrics
(recall@k, MRR, source-attribution) over the `InMemoryRetriever` so it is
reproducible and CI-safe. A `MIN_PASS_RATE` gates the run; `helpdesk eval`
returns non-zero on failure. The CI step is wired by the CI-gate group.

**ADR-0005 tracks extending this with an LLM-judge** for answer relevance once a
CI-safe (faked or cached) judge path exists; the current runner is deliberately
judge-free so the suite stays deterministic.

## Consequences

- Quality regressions surface in CI without burning tokens.
- The judge upgrade is additive behind the same `run_eval()` entrypoint.

See also: `eval/run.py`, `eval/golden.jsonl`.
