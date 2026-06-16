# ADR-0003 — Per-node model tiering & cost accounting

Status: Accepted · Date: 2026-06-13

## Context

A ticket flows through several LangGraph nodes (classify, guardrail, retrieve,
resolve, escalate). Routing every node to the most capable (and most
expensive) model wastes money; the cheap nodes (classification, routing) do not
need a frontier model.

## Decision

Map each node to a **model tier** (`NODE_TIERS` in `pricing.py`). Tiers carry a
`cost_usd(input, output)` price model (gateway pricing, e.g. sonnet $3/$15 per
Mtok). Each LLM call emits a `CostRecord`; the graph accumulates them per ticket
(single-writer `costs` reducer). `to_result` sums them and compares against the
per-tenant soft budget (`ultrahelpdesk_max_cost_per_ticket`, default 0.05),
surfacing an over-budget signal (log + `TicketResult.over_budget`) rather than
silently overspending (ARCH-006).

`pricing.py` is **framework-free** (stdlib + dataclass/enum only) so the cost
policy is a pure domain object, importable without dragging in agentkit/settings
(ARCH-001/004); import-linter enforces this.

## Consequences

- Cheap nodes stay cheap; the price table lives in one place.
- Re-tiering a node is a one-line `NODE_TIERS` change, no graph edits.

See also: `pricing.py`, `graph.py`, `config.py`.
