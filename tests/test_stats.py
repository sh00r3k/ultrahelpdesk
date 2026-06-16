"""Stats math: ok/not-ok rule + breakdowns + resolution_rate/CSAT. Pure, offline."""

from __future__ import annotations

import pytest

from ultrahelpdesk.config import AIMode
from ultrahelpdesk.schemas import Tenant, TicketStatus
from ultrahelpdesk.stats import compute_stats, fleet_stats, tenant_stats
from ultrahelpdesk.store import InMemoryStore

T = "acme"
SECRET = "x" * 40


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
    s.add_tenant(Tenant(id="other", name="O", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
    return s


async def _seed(store, tenant, ext, status, rating=None, category="technical", urgency="low"):
    t = await store.upsert_external_ticket(
        tenant,
        source=tenant,
        external_id=ext,
        subject="s",
        status=status,
        external_category=category,
        rating=rating,
        messages=[{"body": "x"}],
    )
    if urgency:
        await store.set_intent_and_draft(
            tenant, t.id, intent="i", urgency=urgency, category=category, draft="d"
        )
    return t


async def test_ok_not_ok_rule(store):
    # resolved + rating 5 => ok
    await _seed(store, T, "a", TicketStatus.resolved, rating=5)
    # closed, no rating => ok
    await _seed(store, T, "b", TicketStatus.closed)
    # open => not_ok
    await _seed(store, T, "c", TicketStatus.open)
    # resolved + rating 2 => not_ok (bad rating)
    await _seed(store, T, "d", TicketStatus.resolved, rating=2)
    # resolved + rating 3 => neutral (neither)
    await _seed(store, T, "e", TicketStatus.resolved, rating=3)
    s = (await tenant_stats(store, T))
    assert s.total == 5
    # resolved/closed = a,b,d,e = 4 ; open = c
    assert s.resolution_rate == round(4 / 5, 4)
    assert s.pct_unresolved == round(1 / 5, 4)
    # ok = good_ratings(a=5) + resolved_unrated(b) = 1 + 1 = 2
    assert s.ok == 2
    # not_ok = unresolved(c=1) + bad_ratings(d=2 -> 1) = 2
    assert s.not_ok == 2
    # neutral (e, rating 3) counted in neither
    assert s.ok + s.not_ok < s.total


async def test_breakdowns(store):
    await _seed(store, T, "a", TicketStatus.open, category="billing", urgency="high")
    await _seed(store, T, "b", TicketStatus.open, category="billing", urgency="low")
    await _seed(store, T, "c", TicketStatus.resolved, category="technical", urgency="low")
    s = (await tenant_stats(store, T))
    assert s.by_category == {"billing": 2, "technical": 1}
    assert s.by_urgency == {"high": 1, "low": 2}
    assert s.by_status == {"open": 2, "resolved": 1}


async def test_avg_csat(store):
    await _seed(store, T, "a", TicketStatus.resolved, rating=4)
    await _seed(store, T, "b", TicketStatus.resolved, rating=2)
    s = (await tenant_stats(store, T))
    assert s.avg_csat == 3.0


async def test_no_ratings_csat_none(store):
    await _seed(store, T, "a", TicketStatus.open)
    assert (await tenant_stats(store, T)).avg_csat is None


async def test_empty_tenant(store):
    s = (await tenant_stats(store, T))
    assert s.total == 0 and s.resolution_rate == 0.0 and s.ok == 0 and s.not_ok == 0


async def test_fleet_combines_tenants(store):
    await _seed(store, T, "a", TicketStatus.open)
    await _seed(store, "other", "b", TicketStatus.resolved)
    f = (await fleet_stats(store))
    assert f.total == 2 and f.tenant is None
    assert (await tenant_stats(store, T)).total == 1


def test_compute_stats_pure():
    raw = {
        "total": 3,
        "by_status": {"resolved": 2, "open": 1},
        "by_category": {"a": 3},
        "by_urgency": {"low": 3},
        "ratings": [5, 1],
    }
    s = compute_stats(raw, tenant="t")
    assert s.resolution_rate == round(2 / 3, 4)
    # ok: good(5)=1 + resolved_unrated(2-2=0)=1 ; not_ok: open(1)+bad(1)=2
    assert s.ok == 1 and s.not_ok == 2
