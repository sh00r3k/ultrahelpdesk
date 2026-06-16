"""Per-ticket cost budget surfacing (ARCH-006 / F2 / UHD-T02).

The over-budget branch in graph.to_result used to be a literal `pass` — the
computed total was compared to the soft budget and then thrown away, so a
runaway-cost ticket read as "enforced" while overspending silently. These tests
pin the observable signal: a `over_budget` flag on TicketResult, a metrics
counter bump, and a structured warning, with the non-over-budget path untouched.

Dependency-free: drives to_result directly with hand-built CostRecords, no LLM /
Store / Postgres.
"""

from __future__ import annotations

from ultrahelpdesk import graph, metrics
from ultrahelpdesk.config import settings
from ultrahelpdesk.schemas import CostRecord


def _state(*cost_usds: float) -> dict:
    costs = [
        CostRecord(node="resolve", model_id="m", input_tokens=1, output_tokens=1, cost_usd=c)
        for c in cost_usds
    ]
    return {"ticket_id": "t1", "costs": costs}


def test_under_budget_is_not_flagged():
    metrics.reset()
    ceiling = settings.ultrahelpdesk_max_cost_per_ticket
    out = graph.to_result(_state(ceiling / 4, ceiling / 4))
    assert out.over_budget is False
    assert out.total_cost_usd <= ceiling
    assert metrics.over_budget_total() == 0


def test_over_budget_sets_flag_and_counter():
    metrics.reset()
    ceiling = settings.ultrahelpdesk_max_cost_per_ticket
    # Two costs each at the ceiling -> total ~2x over.
    out = graph.to_result(_state(ceiling, ceiling))
    assert out.over_budget is True
    assert out.total_cost_usd > ceiling
    assert metrics.over_budget_total() == 1


def test_over_budget_emits_structured_warning(monkeypatch):
    metrics.reset()
    ceiling = settings.ultrahelpdesk_max_cost_per_ticket
    seen: list[tuple] = []
    monkeypatch.setattr(graph.log, "warning", lambda *a, **k: seen.append((a, k)))
    graph.to_result(_state(ceiling * 3))
    assert seen, "expected a structured warning on over-budget"
    (args, kwargs) = seen[0]
    assert args[0] == "ticket.over_budget"
    assert kwargs["ticket_id"] == "t1"
    assert kwargs["budget_usd"] == ceiling
    assert kwargs["total_usd"] > ceiling


def test_exactly_at_budget_is_not_over():
    """Boundary: total == ceiling is within budget (strict `>` enforcement)."""
    metrics.reset()
    ceiling = settings.ultrahelpdesk_max_cost_per_ticket
    out = graph.to_result(_state(ceiling))
    assert out.over_budget is False
    assert metrics.over_budget_total() == 0
