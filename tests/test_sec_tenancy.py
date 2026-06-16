"""Adversarial cross-tenant isolation tests (red team).

Invariant under attack: a principal of tenant B must NEVER read, reply to,
close, or message a ticket owned by tenant A. Every cross-tenant access must
collapse to 404 at the HTTP layer (never 403 — that would confirm existence —
and never 200) and to None/[]/no-mutation at the store layer.

We mint VALID tokens for tenant B (correct secret, correct role) and aim them at
A-owned ticket ids, plus drive the store directly with tenant=B. A test that
PASSES means the defense held; a FAIL/ERROR reveals a real hole.
"""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.schemas import Role, Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore

A = "acme"
A_SECRET = "acme-secret-key-at-least-32-bytes-long!"
B = "globex"
B_SECRET = "globex-secret-key-at-least-32-byteslong!"


def _mint(tenant: str, secret: str, *, sub: str, role: str, exp_in: int = 300) -> str:
    return jwt.encode(
        {"iss": tenant, "sub": sub, "role": role, "exp": int(time.time()) + exp_in},
        secret,
        algorithm="HS256",
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=A, name="Acme", hmac_secret=A_SECRET, ai_mode=AIMode.off))
    s.add_tenant(Tenant(id=B, name="Globex", hmac_secret=B_SECRET, ai_mode=AIMode.off))
    old = api.store
    api.store = s
    api.app.dependency_overrides[api.get_store] = lambda: s
    yield s
    api.store = old
    api.app.dependency_overrides.clear()


@pytest.fixture
def client(store: InMemoryStore) -> TestClient:
    return TestClient(api.app)


def _open_A_ticket(client: TestClient, *, sub: str = "uA") -> str:
    """Create a ticket owned by tenant A via tenant A's own user principal."""
    tok = _mint(A, A_SECRET, sub=sub, role="user")
    r = client.post(
        "/tickets", headers=_auth(tok), json={"subject": "A-secret", "body": "confidential A body"}
    )
    assert r.status_code == 201, r.text
    return r.json()["ticket"]["id"]


# === HTTP layer: tenant B aimed at A-owned ticket =========================


def test_http_B_manager_reply_to_A_ticket_is_404(client: TestClient) -> None:
    tid = _open_A_ticket(client)
    bmgr = _mint(B, B_SECRET, sub="mB", role="manager")
    r = client.post(f"/tickets/{tid}/reply", headers=_auth(bmgr), json={"body": "intrusion"})
    assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text}"


def test_http_B_manager_close_A_ticket_is_404(client: TestClient) -> None:
    tid = _open_A_ticket(client)
    bmgr = _mint(B, B_SECRET, sub="mB", role="manager")
    r = client.post(f"/tickets/{tid}/close", headers=_auth(bmgr))
    # Must NOT be 200 (closed it) and must NOT be 409 (which would confirm the
    # ticket exists and is in a non-resolved state) — must be a flat 404.
    assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text}"


def test_http_B_user_post_message_to_A_ticket_is_404(client: TestClient) -> None:
    tid = _open_A_ticket(client)
    buser = _mint(B, B_SECRET, sub="uB", role="user")
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(buser), json={"body": "leak?"})
    assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text}"


def test_http_B_user_post_message_with_same_sub_as_A_owner_is_404(client: TestClient) -> None:
    # Collision attack: B's user has the SAME sub string as A's ticket owner.
    tid = _open_A_ticket(client, sub="shared-sub")
    buser = _mint(B, B_SECRET, sub="shared-sub", role="user")
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(buser), json={"body": "leak?"})
    assert r.status_code == 404, f"same-sub cross-tenant access leaked: {r.status_code}"


def test_http_B_manager_list_excludes_A_tickets(client: TestClient) -> None:
    _open_A_ticket(client)
    _open_A_ticket(client, sub="uA2")
    bmgr = _mint(B, B_SECRET, sub="mB", role="manager")
    body = client.get("/tickets", headers=_auth(bmgr)).json()
    assert body == [], f"manager B saw tenant A tickets: {body}"


def test_http_B_user_mine_excludes_A_tickets_same_sub(client: TestClient) -> None:
    _open_A_ticket(client, sub="shared-sub")
    buser = _mint(B, B_SECRET, sub="shared-sub", role="user")
    body = client.get("/tickets/mine", headers=_auth(buser)).json()
    assert body == [], f"user B (same sub) saw tenant A tickets: {body}"


async def test_http_reply_does_not_mutate_A_ticket_state(client: TestClient) -> None:
    """A blocked cross-tenant reply must leave A's ticket untouched (no message,
    no status change)."""
    tid = _open_A_ticket(client)
    bmgr = _mint(B, B_SECRET, sub="mB", role="manager")
    client.post(f"/tickets/{tid}/reply", headers=_auth(bmgr), json={"body": "intrusion"})
    # Inspect via A's own manager.
    amgr = _mint(A, A_SECRET, sub="mA", role="manager")
    a_view = client.get("/tickets", headers=_auth(amgr)).json()
    assert len(a_view) == 1
    assert a_view[0]["status"] == TicketStatus.open  # still open, not resolved
    # The store still has exactly the one opening user message, no B intrusion.
    msgs = await api.store.list_messages(A, tid)
    assert len(msgs) == 1 and msgs[0].is_ai is False
    assert all(m.body != "intrusion" for m in msgs)


def test_http_close_does_not_mutate_A_ticket_state(client: TestClient) -> None:
    tid = _open_A_ticket(client)
    bmgr = _mint(B, B_SECRET, sub="mB", role="manager")
    client.post(f"/tickets/{tid}/close", headers=_auth(bmgr))
    amgr = _mint(A, A_SECRET, sub="mA", role="manager")
    a_view = client.get("/tickets", headers=_auth(amgr)).json()
    assert a_view[0]["status"] == TicketStatus.open


def test_http_B_user_message_does_not_leak_messages(client: TestClient) -> None:
    """The 404 response body must not contain A's confidential message contents."""
    tid = _open_A_ticket(client)
    buser = _mint(B, B_SECRET, sub="uB", role="user")
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(buser), json={"body": "x"})
    assert r.status_code == 404
    assert "confidential" not in r.text.lower()


# === Store layer: tenant=B against A-owned ticket =========================


async def test_store_get_ticket_cross_tenant_none(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(A, subject="s", opened_by="uA", body="b")
    assert await store.get_ticket(B, ticket.id) is None


async def test_store_list_tickets_cross_tenant_empty(store: InMemoryStore) -> None:
    await store.create_ticket(A, subject="s", opened_by="uA", body="b")
    assert await store.list_tickets(B) == []
    assert await store.list_tickets(B, status=TicketStatus.open) == []


async def test_store_list_user_tickets_same_sub_isolated(store: InMemoryStore) -> None:
    await store.create_ticket(A, subject="s", opened_by="shared", body="b")
    assert await store.list_user_tickets(B, "shared") == []


async def test_store_add_message_cross_tenant_returns_none_no_mutation(
    store: InMemoryStore,
) -> None:
    ticket, _ = await store.create_ticket(A, subject="s", opened_by="uA", body="b")
    before = len(await store.list_messages(A, ticket.id))
    res = await store.add_message(
        B, ticket.id, author_role=Role.manager, author_sub="mB", body="intrusion"
    )
    assert res is None
    assert len(await store.list_messages(A, ticket.id)) == before
    assert all(m.body != "intrusion" for m in await store.list_messages(A, ticket.id))


async def test_store_set_status_cross_tenant_returns_none_no_mutation(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(A, subject="s", opened_by="uA", body="b")
    res = await store.set_status(B, ticket.id, TicketStatus.closed)
    assert res is None
    assert (await store.get_ticket(A, ticket.id)).status == TicketStatus.open


async def test_store_list_messages_cross_tenant_empty(store: InMemoryStore) -> None:
    ticket, _ = await store.create_ticket(A, subject="s", opened_by="uA", body="secret body")
    assert await store.list_messages(B, ticket.id) == []


# === Isolation lives in one place (structural) ============================


def test_isolation_funnels_through_single_owned_helper() -> None:
    """get_ticket / add_message / list_messages / set_status must all route
    through the single _owned gate; if any bypasses it, isolation is duplicated
    and fragile. We assert the helper exists and the row-touching methods don't
    re-implement their own tenant check by confirming _owned is referenced."""
    import inspect

    from ultrahelpdesk.store.memory import InMemoryStore as M

    assert hasattr(M, "_owned")
    for meth in ("get_ticket", "add_message", "list_messages", "set_status"):
        src = inspect.getsource(getattr(M, meth))
        assert "_owned" in src, f"{meth} bypasses the single _owned isolation gate"
