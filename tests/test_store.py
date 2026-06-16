"""Store tests: CRUD on InMemoryStore + explicit cross-tenant isolation.

Isolation is the load-bearing invariant — a tenant must never see or mutate
another tenant's rows — so it gets dedicated asserts per method, not just CRUD
happy paths. PgStore is checked only when a live DB is reachable.
"""

from __future__ import annotations

import os

import psycopg
import pytest

from ultrahelpdesk.config import AIMode
from ultrahelpdesk.schemas import Role, Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore, PgStore

T_A = "tenant-a"
T_B = "tenant-b"


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T_A, name="A", hmac_secret="sa", ai_mode=AIMode.draft_only))
    s.add_tenant(Tenant(id=T_B, name="B", hmac_secret="sb"))
    return s


# --- tenants ---------------------------------------------------------------
async def test_get_tenant(store: InMemoryStore) -> None:
    t = await store.get_tenant(T_A)
    assert t is not None and t.ai_mode == AIMode.draft_only
    assert await store.get_tenant("nope") is None


# --- CRUD ------------------------------------------------------------------
async def test_create_ticket_makes_open_ticket_and_first_message(store: InMemoryStore) -> None:
    ticket, msg = await store.create_ticket(T_A, subject="help", opened_by="u1", body="hi")
    assert ticket.tenant_id == T_A
    assert ticket.status == TicketStatus.open
    assert ticket.opened_by == "u1"
    assert msg.ticket_id == ticket.id
    assert msg.author_role == Role.user and msg.author_sub == "u1"
    assert msg.is_ai is False and msg.body == "hi"
    assert await store.list_messages(T_A, ticket.id) == [msg]


async def test_get_ticket_roundtrip(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    assert await store.get_ticket(T_A, ticket.id) == ticket
    assert await store.get_ticket(T_A, "missing") is None


async def test_list_tickets_and_status_filter(store: InMemoryStore) -> None:
    t1, _ = await store.create_ticket(T_A, subject="1", opened_by="u1", body="b")
    t2, _ = await store.create_ticket(T_A, subject="2", opened_by="u2", body="b")
    await store.set_status(T_A, t2.id, TicketStatus.resolved)
    ids = {t.id for t in await store.list_tickets(T_A)}
    assert ids == {t1.id, t2.id}
    resolved = await store.list_tickets(T_A, status=TicketStatus.resolved)
    assert [t.id for t in resolved] == [t2.id]


async def test_list_user_tickets_scopes_to_owner(store: InMemoryStore) -> None:
    t1, _ = await store.create_ticket(T_A, subject="1", opened_by="u1", body="b")
    await store.create_ticket(T_A, subject="2", opened_by="u2", body="b")
    mine = await store.list_user_tickets(T_A, "u1")
    assert [t.id for t in mine] == [t1.id]


async def test_add_message_appends_and_touches_updated_at(store: InMemoryStore) -> None:
    ticket, first = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    m = await store.add_message(
        T_A, ticket.id, author_role=Role.manager, author_sub="ai", body="reply", is_ai=True
    )
    assert m is not None and m.is_ai is True
    msgs = await store.list_messages(T_A, ticket.id)
    assert [x.id for x in msgs] == [first.id, m.id]
    refreshed = await store.get_ticket(T_A, ticket.id)
    assert refreshed is not None and refreshed.updated_at >= ticket.updated_at


async def test_set_status_updates(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    out = await store.set_status(T_A, ticket.id, TicketStatus.pending_human)
    assert out is not None and out.status == TicketStatus.pending_human
    assert (await store.get_ticket(T_A, ticket.id)).status == TicketStatus.pending_human


async def test_add_message_and_set_status_on_missing_ticket_return_none(
    store: InMemoryStore,
) -> None:
    assert (
        await store.add_message(T_A, "nope", author_role=Role.user, author_sub="u1", body="x")
        is None
    )
    assert await store.set_status(T_A, "nope", TicketStatus.closed) is None
    assert await store.list_messages(T_A, "nope") == []


# --- TENANCY ISOLATION -----------------------------------------------------
async def test_get_ticket_cross_tenant_returns_none(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    assert await store.get_ticket(T_B, ticket.id) is None  # B cannot see A's ticket


async def test_list_tickets_excludes_other_tenant(store: InMemoryStore) -> None:
    a, _ = await store.create_ticket(T_A, subject="a", opened_by="u1", body="b")
    b, _ = await store.create_ticket(T_B, subject="b", opened_by="u9", body="b")
    assert [t.id for t in await store.list_tickets(T_A)] == [a.id]
    assert [t.id for t in await store.list_tickets(T_B)] == [b.id]


async def test_list_user_tickets_isolated(store: InMemoryStore) -> None:
    await store.create_ticket(T_A, subject="a", opened_by="shared", body="b")
    await store.create_ticket(T_B, subject="b", opened_by="shared", body="b")
    # same sub string across tenants must not bleed
    assert len(await store.list_user_tickets(T_A, "shared")) == 1
    assert len(await store.list_user_tickets(T_B, "shared")) == 1


async def test_add_message_cross_tenant_returns_none_and_does_not_mutate(
    store: InMemoryStore,
) -> None:
    ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    before = await store.list_messages(T_A, ticket.id)
    assert (
        await store.add_message(T_B, ticket.id, author_role=Role.user, author_sub="x", body="evil")
        is None
    )
    assert await store.list_messages(T_A, ticket.id) == before  # unchanged
    assert await store.list_messages(T_B, ticket.id) == []  # B sees nothing


async def test_set_status_cross_tenant_returns_none_and_does_not_mutate(
    store: InMemoryStore,
) -> None:
    ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    assert await store.set_status(T_B, ticket.id, TicketStatus.closed) is None
    still = await store.get_ticket(T_A, ticket.id)
    assert still is not None and still.status == TicketStatus.open  # untouched


# --- support-intelligence store methods ------------------------------------
async def test_upsert_external_idempotent(store: InMemoryStore) -> None:
    t1 = await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="x1",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "hi"}],
    )
    t2 = await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="x1",
        subject="s2",
        status=TicketStatus.resolved,
        messages=[{"body": "hi again"}],
    )
    assert t1.id == t2.id  # same key => same ticket
    assert len(await store.list_tickets(T_A)) == 1
    assert (await store.get_ticket(T_A, t1.id)).status == TicketStatus.resolved


async def test_upsert_external_preserves_draft_on_reingest(store: InMemoryStore) -> None:
    t = await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="x",
        subject="s",
        status=TicketStatus.open,
        draft="kept",
        classified=True,
        messages=[{"body": "b"}],
    )
    await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="x",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "b"}],
    )
    refreshed = await store.get_ticket(T_A, t.id)
    assert refreshed.draft == "kept" and refreshed.classified is True


async def test_list_for_analysis_only_unclassified(store: InMemoryStore) -> None:
    await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="u",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "b"}],
    )
    await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="c",
        subject="s",
        status=TicketStatus.open,
        classified=True,
        messages=[{"body": "b"}],
    )
    assert len(await store.list_tickets_for_analysis(T_A)) == 2
    assert len(await store.list_tickets_for_analysis(T_A, only_unclassified=True)) == 1


async def test_set_intent_and_draft(store: InMemoryStore) -> None:
    t = await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="i",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "b"}],
    )
    out = await store.set_intent_and_draft(
        T_A, t.id, intent="billing", urgency="high", category="billing", draft="d"
    )
    assert out.intent == "billing" and out.urgency == "high"
    assert out.classified is True and out.draft == "d"


async def test_ticket_stats_aggregates(store: InMemoryStore) -> None:
    await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="a",
        subject="s",
        status=TicketStatus.open,
        external_category="tech",
        rating=5,
        messages=[{"body": "b"}],
    )
    await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="b",
        subject="s",
        status=TicketStatus.resolved,
        external_category="tech",
        messages=[{"body": "b"}],
    )
    raw = await store.ticket_stats(T_A)
    assert raw["total"] == 2
    assert raw["by_category"] == {"tech": 2}
    assert raw["ratings"] == [5]


async def test_external_isolation_across_tenants(store: InMemoryStore) -> None:
    a = await store.upsert_external_ticket(
        T_A,
        source=T_A,
        external_id="dup",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "b"}],
    )
    b = await store.upsert_external_ticket(
        T_B,
        source=T_B,
        external_id="dup",
        subject="s",
        status=TicketStatus.open,
        messages=[{"body": "b"}],
    )
    # same external_id across tenants must be two distinct tickets
    assert a.id != b.id
    assert await store.get_ticket(T_B, a.id) is None


async def test_report_save_and_latest(store: InMemoryStore) -> None:
    from datetime import datetime, timedelta, timezone

    from ultrahelpdesk.schemas import SupportReport

    base = datetime(2026, 6, 1, tzinfo=timezone.utc)
    await store.save_report(
        SupportReport(
            id="r1",
            tenant_id=T_A,
            scope="tenant",
            period_start=base,
            period_end=base,
            markdown="# old",
            stats={},
            created_at=base,
        )
    )
    await store.save_report(
        SupportReport(
            id="r2",
            tenant_id=T_A,
            scope="tenant",
            period_start=base,
            period_end=base,
            markdown="# new",
            stats={},
            created_at=base + timedelta(hours=1),
        )
    )
    latest = await store.get_latest_report(T_A)
    assert latest is not None and latest.id == "r2"
    assert [r.id for r in await store.list_reports(T_A)] == ["r2", "r1"]
    assert await store.get_latest_report(T_B) is None  # tenant isolation


# --- PgStore (live DB only) ------------------------------------------------
def _pg_reachable() -> bool:
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        return False
    try:
        with psycopg.connect(dsn, connect_timeout=2):
            return True
    except Exception:
        return False


@pytest.mark.skipif(not _pg_reachable(), reason="no live Postgres (DATABASE_URL)")
async def test_pgstore_isolation_smoke() -> None:
    dsn = os.environ["DATABASE_URL"]
    s = PgStore(dsn)
    s.init_schema()
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute(
            "INSERT INTO tenant (id, name, hmac_secret) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (T_A, "A", "sa"),
        )
        c.execute(
            "INSERT INTO tenant (id, name, hmac_secret) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (T_B, "B", "sb"),
        )
    ticket, _ = await s.create_ticket(T_A, subject="s", opened_by="u1", body="b")
    assert await s.get_ticket(T_B, ticket.id) is None
    assert await s.set_status(T_B, ticket.id, TicketStatus.closed) is None
    assert (await s.get_ticket(T_A, ticket.id)).status == TicketStatus.open
