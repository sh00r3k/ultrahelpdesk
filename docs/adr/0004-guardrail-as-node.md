# ADR-0004 — Prompt-injection guardrail as a graph node

Status: Accepted · Date: 2026-06-13

## Context

User messages (and, via RAG, retrieved KB chunks) are untrusted and may carry
prompt-injection payloads (OWASP LLM01). We need a screening step that can
escalate to a human before any auto-resolution reaches a customer.

## Decision

Implement screening as an explicit LangGraph **node** (`guardrail_node`), not a
hidden middleware. It runs after `classify` and before `retrieve`; on a hit it
routes to `escalate`. `guardrails.screen()` normalises input (NFKC, strips
zero-width / C0 / C1 / bidi control characters — SEC-08) then applies the
regex screen. Retrieved KB chunks are additionally wrapped in untrusted-data
delimiters with a spotlighting system line in `resolve_node` (SEC-01), and
ingested chunk text is screened at ingest time.

Today this is a deterministic regex classifier. **ADR-0004 tracks upgrading it
to an LLM-judge classifier** trained on a labelled set once we have one.

## Consequences

- The guard is visible in the graph and unit-testable in isolation.
- Normalisation can shift exact regex matches; covered by the guardrail tests.

See also: `guardrails.py`, `graph.py`.
