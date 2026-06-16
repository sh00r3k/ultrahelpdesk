"""Ops-authenticated CROSS-TENANT staff ticket endpoints (the fleet dashboard's
llm-gateway-reply replacement).

These are PARALLEL to the per-tenant manager endpoints: same store +
assert_transition logic, but gated by the shared-fleet ops token (ops_guard,
role admin|manager) instead of a per-tenant HMAC host token. The {tenant} path
segment scopes every store call, so an ops caller reads + operates ANY tenant
without that tenant's HMAC secret — but never mixes two tenants in one call.

Offline: in-memory store, no LLM, no network. Asserts the auth gate, cross-tenant
read/reply/close, that a reply resolves + emits SSE, 404 for a wrong-tenant
ticket, and the draft_only invariant (the reply is a human send; the AI is never
invoked from this path)."""

from __future__ import annotations

import asyncio
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.events import hub, ticket_channel
from ultrahelpdesk.schemas import Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore

# Two tenants so we can prove cross-tenant operation + wrong-tenant isolation.
T1 = "acme"
T2 = "demo"
SECRET1 = "z" * 40
SECRET2 = "y" * 40
OPS = "ops-shared-fleet-secret-at-least-32-bytes!!"


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T1, name="Acme", hmac_secret=SECRET1, ai_mode=AIMode.draft_only))
    s.add_tenant(Tenant(id=T2, name="LLM", hmac_secret=SECRET2, ai_mode=AIMode.draft_only))
    return s


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(api.settings, "ops_jwt_secret", OPS)
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


def _ops_token(role: str = "admin", sub: str | None = None) -> str:
    claims: dict = {"role": role, "exp": int(time.time()) + 300}
    if sub is not None:
        claims["sub"] = sub
    return jwt.encode(claims, OPS, algorithm="HS256")


def _h(tok: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {tok}"}


_seed_counter = {"n": 0}


async def _seed_ticket(
    store: InMemoryStore,
    tenant: str,
    *,
    status=TicketStatus.pending_human,
    subject="card declined",
    draft="Please retry your card.",
) -> str:
    """Seed one ingested ticket with triage + a draft (the support-intel shape).

    external_id is unique per call so multiple seeds in one tenant don't collide
    on the (tenant, source, external_id) idempotency key."""
    _seed_counter["n"] += 1
    t = await store.upsert_external_ticket(
        tenant,
        source=tenant,
        external_id=f"{tenant}-ext-{_seed_counter['n']}",
        subject=subject,
        status=status,
        external_category="billing",
        messages=[{"body": "my card was declined"}],
        draft=draft,
        classified=True,
    )
    return t.id


# --- ops-auth gate ---------------------------------------------------------


def test_admin_tickets_requires_ops(client):
    assert client.get(f"/admin/tickets?tenant={T1}").status_code == 401


def test_admin_tickets_rejects_non_admin(client):
    tok = _ops_token(role="user")
    assert client.get(f"/admin/tickets?tenant={T1}", headers=_h(tok)).status_code == 403


async def test_admin_tickets_manager_role_allowed(client, store):
    await _seed_ticket(store, T1)
    tok = _ops_token(role="manager")
    assert client.get(f"/admin/tickets?tenant={T1}", headers=_h(tok)).status_code == 200


async def test_admin_thread_requires_ops(client, store):
    tid = await _seed_ticket(store, T1)
    assert client.get(f"/admin/tickets/{T1}/{tid}").status_code == 401


async def test_admin_reply_requires_ops(client, store):
    tid = await _seed_ticket(store, T1)
    assert client.post(f"/admin/tickets/{T1}/{tid}/reply", json={"body": "x"}).status_code == 401


async def test_admin_reply_rejects_non_admin(client, store):
    tid = await _seed_ticket(store, T1)
    tok = _ops_token(role="user")
    r = client.post(f"/admin/tickets/{T1}/{tid}/reply", headers=_h(tok), json={"body": "x"})
    assert r.status_code == 403


# --- cross-tenant read -----------------------------------------------------


async def test_admin_list_tickets_scoped_to_tenant(client, store):
    await _seed_ticket(store, T1, subject="acme one")
    await _seed_ticket(store, T2, subject="llm one")
    tok = _ops_token()
    rows = client.get(f"/admin/tickets?tenant={T1}", headers=_h(tok)).json()
    assert {r["subject"] for r in rows} == {"acme one"}
    other = client.get(f"/admin/tickets?tenant={T2}", headers=_h(tok)).json()
    assert {r["subject"] for r in other} == {"llm one"}


async def test_admin_list_tickets_filter_by_status(client, store):
    await _seed_ticket(store, T1, status=TicketStatus.open, subject="open one")
    await _seed_ticket(store, T1, status=TicketStatus.resolved, subject="resolved one")
    tok = _ops_token()
    rows = client.get(f"/admin/tickets?tenant={T1}&status=open", headers=_h(tok)).json()
    assert [r["subject"] for r in rows] == ["open one"]


async def test_admin_list_rows_carry_triage_and_draft(client, store):
    await _seed_ticket(store, T1)
    tok = _ops_token()
    rows = client.get(f"/admin/tickets?tenant={T1}", headers=_h(tok)).json()
    row = rows[0]
    assert row["external_category"] == "billing"
    assert row["draft"] == "Please retry your card."
    assert row["classified"] is True


async def test_admin_thread_returns_full_view(client, store):
    tid = await _seed_ticket(store, T1)
    tok = _ops_token()
    body = client.get(f"/admin/tickets/{T1}/{tid}", headers=_h(tok)).json()
    assert body["ticket"]["id"] == tid
    assert body["draft"] == "Please retry your card."
    assert body["category"] == "billing"
    assert len(body["messages"]) == 1


async def test_admin_thread_wrong_tenant_404(client, store):
    tid = await _seed_ticket(store, T1)
    tok = _ops_token()
    # Same ticket id, asked under the OTHER tenant → not found (no leak).
    assert client.get(f"/admin/tickets/{T2}/{tid}", headers=_h(tok)).status_code == 404


# --- cross-tenant reply (human send, resolves) -----------------------------


async def test_admin_reply_resolves_and_author_is_ops_sub(client, store):
    tid = await _seed_ticket(store, T1, status=TicketStatus.pending_human)
    tok = _ops_token(sub="op-jane")
    r = client.post(f"/admin/tickets/{T1}/{tid}/reply", headers=_h(tok), json={"body": "fixed it"})
    assert r.status_code == 200
    data = r.json()
    assert data["ticket"]["status"] == TicketStatus.resolved
    last = data["messages"][-1]
    assert last["body"] == "fixed it"
    assert last["is_ai"] is False  # draft_only: a HUMAN send, never an AI auto-send
    assert last["author_role"] == "manager"
    assert last["author_sub"] == "op-jane"


async def test_admin_reply_sub_defaults_when_absent(client, store):
    tid = await _seed_ticket(store, T1)
    tok = _ops_token()  # no sub claim (matches the existing ops-token shape)
    data = client.post(
        f"/admin/tickets/{T1}/{tid}/reply", headers=_h(tok), json={"body": "ok"}
    ).json()
    assert data["messages"][-1]["author_sub"] == "ops"


async def test_admin_reply_open_ticket_resolves(client, store):
    tid = await _seed_ticket(store, T1, status=TicketStatus.open)
    tok = _ops_token()
    data = client.post(
        f"/admin/tickets/{T1}/{tid}/reply", headers=_h(tok), json={"body": "done"}
    ).json()
    assert data["ticket"]["status"] == TicketStatus.resolved


async def test_admin_reply_cross_tenant(client, store):
    """An ops caller replies into T2 without ever holding T2's HMAC secret."""
    tid = await _seed_ticket(store, T2, subject="llm ticket")
    tok = _ops_token(sub="op")
    r = client.post(f"/admin/tickets/{T2}/{tid}/reply", headers=_h(tok), json={"body": "hi"})
    assert r.status_code == 200
    assert r.json()["ticket"]["status"] == TicketStatus.resolved


async def test_admin_reply_wrong_tenant_404(client, store):
    tid = await _seed_ticket(store, T1)
    tok = _ops_token()
    r = client.post(f"/admin/tickets/{T2}/{tid}/reply", headers=_h(tok), json={"body": "x"})
    assert r.status_code == 404


def test_admin_reply_emits_sse_message_and_status():
    """The reply publishes BOTH a message and a status event on the ticket
    channel so a live user widget / staff console updates immediately."""
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T1, name="Acme", hmac_secret=SECRET1, ai_mode=AIMode.draft_only))
    old = api.store
    api.store = s
    api.app.dependency_overrides[api.get_store] = lambda: s
    api.settings.ops_jwt_secret = OPS

    async def scenario() -> list[dict]:
        tid = await _seed_ticket(s, T1, status=TicketStatus.pending_human)
        hub.bind_loop(asyncio.get_running_loop())
        events: list[dict] = []
        sub = hub.subscribe(ticket_channel(T1, tid))

        async def collect() -> None:
            async for ev in sub:
                events.append(ev)
                if len(events) >= 2:
                    break

        task = asyncio.create_task(collect())
        await asyncio.sleep(0.01)
        client = TestClient(api.app)
        # Run the sync TestClient call off the loop so publish_threadsafe can hop back.
        await asyncio.to_thread(
            client.post,
            f"/admin/tickets/{T1}/{tid}/reply",
            headers=_h(_ops_token(sub="op")),
            json={"body": "resolved by ops"},
        )
        await asyncio.wait_for(task, timeout=2.0)
        return events

    try:
        events = asyncio.run(scenario())
    finally:
        api.store = old
        api.app.dependency_overrides.clear()

    kinds = {e["type"] for e in events}
    assert "message" in kinds and "status" in kinds
    status_ev = next(e for e in events if e["type"] == "status")
    assert status_ev["status"] == TicketStatus.resolved.value
    msg_ev = next(e for e in events if e["type"] == "message")
    assert msg_ev["message"]["is_ai"] is False  # draft_only: human send


# --- cross-tenant close ----------------------------------------------------


async def test_admin_close_resolved_ticket(client, store):
    tid = await _seed_ticket(store, T1, status=TicketStatus.resolved)
    tok = _ops_token()
    r = client.post(f"/admin/tickets/{T1}/{tid}/close", headers=_h(tok))
    assert r.status_code == 200 and r.json()["status"] == TicketStatus.closed


async def test_admin_close_open_ticket_force_closes(client, store):
    # Ops force-close: closing an OPEN ticket walks open → resolved → closed so the
    # operator console's "Close ticket" works without a prior reply (more permissive
    # than the strict per-tenant manager_close, which still 409s here).
    tid = await _seed_ticket(store, T1, status=TicketStatus.open)
    tok = _ops_token()
    r = client.post(f"/admin/tickets/{T1}/{tid}/close", headers=_h(tok))
    assert r.status_code == 200 and r.json()["status"] == TicketStatus.closed


async def test_admin_close_requires_ops(client, store):
    tid = await _seed_ticket(store, T1, status=TicketStatus.resolved)
    assert client.post(f"/admin/tickets/{T1}/{tid}/close").status_code == 401


async def test_admin_close_wrong_tenant_404(client, store):
    tid = await _seed_ticket(store, T1, status=TicketStatus.resolved)
    tok = _ops_token()
    assert client.post(f"/admin/tickets/{T2}/{tid}/close", headers=_h(tok)).status_code == 404


# --- draft_only invariant --------------------------------------------------


async def test_reply_then_resolved_via_close_full_flow_no_ai_send(client, store):
    """End-to-end: pending_human → ops reply (human, resolves) → ops close. At no
    point is an is_ai message appended by this path (the AI never auto-sends)."""
    tid = await _seed_ticket(store, T1, status=TicketStatus.pending_human)
    tok = _ops_token(sub="op")
    reply = client.post(
        f"/admin/tickets/{T1}/{tid}/reply", headers=_h(tok), json={"body": "human answer"}
    ).json()
    # The seeded thread had only the user message; the reply added exactly one
    # human (non-ai) message — no AI draft was sent.
    appended = [m for m in reply["messages"] if not m.get("is_ai", False)]
    assert any(m["author_sub"] == "op" and m["body"] == "human answer" for m in appended)
    assert all(m["is_ai"] is False for m in reply["messages"])
    close = client.post(f"/admin/tickets/{T1}/{tid}/close", headers=_h(tok))
    assert close.json()["status"] == TicketStatus.closed
