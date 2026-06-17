"""Support-intelligence stats: ok/not-ok + breakdowns, per tenant and combined.

Pure functions over the store's raw aggregates (`store.ticket_stats`) so the math
is unit-testable without a DB. The ok/not-ok rule is the headline metric the fleet
dashboard surfaces:

  ok      = resolved/closed AND (rating >= 4 OR no rating captured)
  not_ok  = unresolved (open/pending_human) OR rating <= 2

A resolved ticket with rating == 3 is neither (neutral): it counts toward total
and resolution_rate but not ok/not_ok, so ok + not_ok need not equal total.
"""

from __future__ import annotations

from typing import Any

from .schemas import SupportStats, TicketStatus
from .store import Store

_RESOLVED = {TicketStatus.resolved.value, TicketStatus.closed.value}
_UNRESOLVED = {TicketStatus.open.value, TicketStatus.pending_human.value}


def compute_stats(raw: dict[str, Any], *, tenant: str | None = None) -> SupportStats:
    """Turn store.ticket_stats() output into a SupportStats with ok/not-ok.

    ok/not-ok are computed at the aggregate level. Because raw aggregates don't
    join status×rating per row, we use a defensible approximation that the store
    can later make exact: ratings are bucketed independently, and resolved
    tickets without a rating count as ok. See module docstring for the rule.
    """
    by_status: dict[str, int] = dict(raw.get("by_status", {}))
    by_category: dict[str, int] = dict(raw.get("by_category", {}))
    by_urgency: dict[str, int] = dict(raw.get("by_urgency", {}))
    ratings: list[int] = list(raw.get("ratings", []))
    total = raw.get("total", sum(by_status.values()))

    resolved = sum(by_status.get(s, 0) for s in _RESOLVED)
    unresolved = sum(by_status.get(s, 0) for s in _UNRESOLVED)

    good_ratings = sum(1 for r in ratings if r >= 4)
    bad_ratings = sum(1 for r in ratings if r <= 2)
    rated = len(ratings)

    # Prefer the store's EXACT per-row ok/not-ok (each ticket counted once, sets
    # disjoint). Fall back to the aggregate approximation only if absent.
    if "ok" in raw and "not_ok" in raw:
        ok = int(raw["ok"])
        not_ok = int(raw["not_ok"])
    else:
        resolved_unrated = max(resolved - rated, 0)
        ok = good_ratings + resolved_unrated
        not_ok = unresolved + bad_ratings

    resolution_rate = round(resolved / total, 4) if total else 0.0
    pct_unresolved = round(unresolved / total, 4) if total else 0.0
    avg_csat = round(sum(ratings) / rated, 2) if rated else None

    return SupportStats(
        tenant=tenant,
        total=total,
        by_status=by_status,
        by_category=by_category,
        by_urgency=by_urgency,
        resolution_rate=resolution_rate,
        avg_csat=avg_csat,
        pct_unresolved=pct_unresolved,
        ok=ok,
        not_ok=not_ok,
    )


async def tenant_stats(store: Store, tenant: str) -> SupportStats:
    return compute_stats(await store.ticket_stats(tenant), tenant=tenant)


async def fleet_stats(store: Store) -> SupportStats:
    return compute_stats(await store.ticket_stats(None), tenant=None)
