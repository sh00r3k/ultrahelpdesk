"""SSE endpoints + staff-console API + write-path → hub wiring.

Two layers, both offline:
  * HTTP gate tests over the TestClient assert the SSE endpoints reject bad
    token / wrong role / cross-tenant / foreign-owner BEFORE opening a stream
    (the HTTPException is raised synchronously, so no long-lived connection).
  * Write-path wiring tests subscribe directly to the process hub and then hit
    the ordinary (synchronous) endpoints, asserting the publish lands on the
    right channel. This exercises the exact publish calls the SSE generators
    fan out, without the TestClient+long-lived-SSE transport (which deadlocks
    a synchronous test client). Live fan-out itself is covered in test_events.py.
"""

from __future__ import annotations

import asyncio
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.events import staff_channel, ticket_channel
from ultrahelpdesk.schemas import Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore

TENANT = "demo"
SECRET = "demo-secret-at-least-32-bytes-long!"
OTHER = "globex"
OTHER_SECRET = "globex-secret-at-least-32-bytes-long-xx!"


def _mint(tenant: str, secret: str, *, sub: str, role: str, exp_in: int = 300) -> str:
    return jwt.encode(
        {"iss": tenant, "sub": sub, "role": role, "exp": int(time.time()) + exp_in},
        secret,
        algorithm="HS256",
    )


def _auth(tok: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def fresh_store():
    s = InMemoryStore()
    # off mode: opening a ticket never invokes the LLM graph (tests are offline).
    s.add_tenant(Tenant(id=TENANT, name="LLM", hmac_secret=SECRET, ai_mode=AIMode.off))
    s.add_tenant(Tenant(id=OTHER, name="Globex", hmac_secret=OTHER_SECRET, ai_mode=AIMode.off))
    old_store = api.store
    api.store = s
    api.app.dependency_overrides[api.get_store] = lambda: s
    yield s
    api.store = old_store
    api.app.dependency_overrides.clear()


@pytest.fixture
def client(fresh_store):
    return TestClient(api.app)


# --- SSE auth / role / tenancy gates (synchronous rejections) -------------


def test_ticket_stream_missing_token_401(client) -> None:
    assert client.get("/tickets/whatever/stream").status_code == 401


def test_ticket_stream_manager_role_403(client, fresh_store) -> None:
    utok = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(utok), json={"subject": "S", "body": "b"}).json()[
        "ticket"
    ]["id"]
    mtok = _mint(TENANT, SECRET, sub="m1", role="manager")
    assert client.get(f"/tickets/{tid}/stream?access_token={mtok}").status_code == 403


def test_ticket_stream_cross_tenant_404(client, fresh_store) -> None:
    utok = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(utok), json={"subject": "S", "body": "b"}).json()[
        "ticket"
    ]["id"]
    intruder = _mint(OTHER, OTHER_SECRET, sub="x", role="user")
    assert client.get(f"/tickets/{tid}/stream?access_token={intruder}").status_code == 404


def test_ticket_stream_foreign_user_404(client, fresh_store) -> None:
    owner = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(owner), json={"subject": "S", "body": "b"}).json()[
        "ticket"
    ]["id"]
    other = _mint(TENANT, SECRET, sub="u2", role="user")
    assert client.get(f"/tickets/{tid}/stream?access_token={other}").status_code == 404


def test_staff_stream_missing_token_401(client) -> None:
    assert client.get("/staff/stream").status_code == 401


def test_staff_stream_user_role_403(client) -> None:
    utok = _mint(TENANT, SECRET, sub="u1", role="user")
    assert client.get(f"/staff/stream?access_token={utok}").status_code == 403


def test_staff_stream_bad_tenant_401(client) -> None:
    tok = _mint("nope", "x" * 40, sub="u1", role="manager")
    assert client.get(f"/staff/stream?access_token={tok}").status_code == 401


# --- write-path → hub publish wiring --------------------------------------


def _collect(channel: str, n: int, action) -> list[dict]:
    """Subscribe to `channel`, run the sync `action()` (an endpoint call) in a
    worker thread so its publish_threadsafe lands on this loop, and collect `n`
    events. Returns the events (raises on timeout)."""

    async def run() -> list[dict]:
        api.hub.bind_loop(asyncio.get_running_loop())
        agen = api.hub.subscribe(channel)
        nxt = asyncio.ensure_future(agen.__anext__())
        await asyncio.sleep(0)  # register the queue before publishing
        await asyncio.to_thread(action)
        out: list[dict] = []
        out.append(await asyncio.wait_for(nxt, timeout=2.0))
        for _ in range(n - 1):
            out.append(await asyncio.wait_for(agen.__anext__(), timeout=2.0))
        await agen.aclose()
        return out

    return asyncio.run(run())


def test_open_ticket_publishes_new_ticket_and_message(client, fresh_store) -> None:
    """Opening a ticket fans a ticket_new event to the staff feed."""
    utok = _mint(TENANT, SECRET, sub="u1", role="user")

    def action() -> None:
        client.post("/tickets", headers=_auth(utok), json={"subject": "S", "body": "hello"})

    events = _collect(staff_channel(TENANT), 1, action)
    assert events[0]["type"] == "ticket_new"
    assert events[0]["tenant"] == TENANT
    assert events[0]["ticket"]["subject"] == "S"


def test_manager_reply_publishes_message_and_status(client, fresh_store) -> None:
    """A human reply lands on the ticket channel as a message + a status event."""
    utok = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(utok), json={"subject": "S", "body": "b"}).json()[
        "ticket"
    ]["id"]
    mtok = _mint(TENANT, SECRET, sub="m1", role="manager")

    def action() -> None:
        client.post(f"/tickets/{tid}/reply", headers=_auth(mtok), json={"body": "fixed"})

    events = _collect(ticket_channel(TENANT, tid), 2, action)
    kinds = {e["type"] for e in events}
    assert kinds == {"message", "status"}
    msg = next(e for e in events if e["type"] == "message")
    assert msg["message"]["body"] == "fixed" and msg["message"]["author_sub"] == "m1"
    st = next(e for e in events if e["type"] == "status")
    assert st["status"] == TicketStatus.resolved.value


# --- staff thread shape (GET /tickets/{id}) -------------------------------


async def test_get_ticket_thread_shape(client, fresh_store) -> None:
    s = fresh_store
    await s.upsert_external_ticket(
        TENANT,
        source=TENANT,
        external_id="e1",
        subject="VPN dead",
        status=TicketStatus.open,
        external_category="technical",
        messages=[{"body": "it crashes"}],
    )
    tid = (await s.list_tickets(TENANT))[0].id
    await s.set_intent_and_draft(
        TENANT,
        tid,
        intent="technical+human",
        urgency="high",
        category="technical",
        draft="Please update to v2.",
    )
    mtok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.get(f"/tickets/{tid}", headers=_auth(mtok))
    assert r.status_code == 200
    body = r.json()
    assert body["ticket"]["id"] == tid
    assert body["draft"] == "Please update to v2."
    assert body["intent"] == "technical+human"
    assert body["urgency"] == "high"
    assert body["category"] == "technical"
    assert [m["body"] for m in body["messages"]] == ["it crashes"]


async def test_get_ticket_thread_cross_tenant_404(client, fresh_store) -> None:
    s = fresh_store
    await s.create_ticket(TENANT, subject="S", opened_by="u1", body="b")
    tid = (await s.list_tickets(TENANT))[0].id
    other_mgr = _mint(OTHER, OTHER_SECRET, sub="m9", role="manager")
    assert client.get(f"/tickets/{tid}", headers=_auth(other_mgr)).status_code == 404


async def test_get_ticket_thread_user_role_403(client, fresh_store) -> None:
    s = fresh_store
    await s.create_ticket(TENANT, subject="S", opened_by="u1", body="b")
    tid = (await s.list_tickets(TENANT))[0].id
    utok = _mint(TENANT, SECRET, sub="u1", role="user")
    assert client.get(f"/tickets/{tid}", headers=_auth(utok)).status_code == 403
