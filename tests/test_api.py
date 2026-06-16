"""API surface tests (architecture §4): endpoint happy paths + role/tenant gates.

Host tokens are minted in-test with jwt.encode (the host's job in prod). The
graph invoker is overridden via FastAPI dependency_overrides with a fake that
returns a canned TicketResult, so no real LLM/graph runs and no API key is
needed. The module-level store is reset per test to keep cases isolated.
"""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.schemas import (
    Category,
    Classification,
    Resolution,
    Tenant,
    TicketResult,
    TicketStatus,
    Urgency,
)
from ultrahelpdesk.store import InMemoryStore

TENANT = "acme"
SECRET = "dev-secret-key-at-least-32-bytes-long!"
OTHER_TENANT = "globex"
OTHER_SECRET = "other-secret-key-at-least-32-bytes-long!"


def _mint(tenant: str, secret: str, *, sub: str, role: str, exp_in: int = 300) -> str:
    return jwt.encode(
        {"iss": tenant, "sub": sub, "role": role, "exp": int(time.time()) + exp_in},
        secret,
        algorithm="HS256",
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _fake_invoke(
    answer: str = "Here is your answer.",
    *,
    confident: bool = True,
    needs_human: bool = False,
    escalated: bool = False,
) -> object:
    async def _invoke(text: str) -> TicketResult:
        return TicketResult(
            ticket_id="tkt_fake",
            classification=Classification(
                category=Category.how_to,
                urgency=Urgency.low,
                language="en",
                needs_human=needs_human,
            ),
            resolution=Resolution(
                answer=answer, confident=confident, confidence=0.9 if confident else 0.1
            ),
            escalated=escalated,
        )

    return _invoke


@pytest.fixture
def fresh_store():
    """Reset the module-level store with two tenants for isolation tests."""
    s = InMemoryStore()
    s.add_tenant(Tenant(id=TENANT, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.off))
    s.add_tenant(
        Tenant(id=OTHER_TENANT, name="Globex", hmac_secret=OTHER_SECRET, ai_mode=AIMode.off)
    )
    old = api.store
    api.store = s
    api.app.dependency_overrides[api.get_store] = lambda: s
    yield s
    api.store = old
    api.app.dependency_overrides.clear()


@pytest.fixture
def client(fresh_store):
    return TestClient(api.app)


def _set_mode(
    store: InMemoryStore, mode: AIMode, tenant: str = TENANT, secret: str = SECRET
) -> None:
    store.add_tenant(Tenant(id=tenant, name=tenant, hmac_secret=secret, ai_mode=mode))


# --- auth gate ------------------------------------------------------------


def test_missing_token_401(client) -> None:
    assert client.get("/tickets/mine").status_code == 401


def test_malformed_token_401(client) -> None:
    r = client.get("/tickets/mine", headers=_auth("not-a-jwt"))
    assert r.status_code == 401


def test_unknown_tenant_401(client) -> None:
    tok = _mint("nope", "x-padded-to-thirty-two-bytes-long!!", sub="u1", role="user")
    assert client.get("/tickets/mine", headers=_auth(tok)).status_code == 401


def test_bad_signature_401(client) -> None:
    tok = _mint(TENANT, "wrong-secret-padded-to-thirty-two-by!", sub="u1", role="user")
    assert client.get("/tickets/mine", headers=_auth(tok)).status_code == 401


def test_expired_401(client) -> None:
    tok = _mint(TENANT, SECRET, sub="u1", role="user", exp_in=-10)
    assert client.get("/tickets/mine", headers=_auth(tok)).status_code == 401


def test_healthz_public(client) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


# --- user happy paths -----------------------------------------------------


def test_open_ticket_off_mode(client, fresh_store) -> None:
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post("/tickets", headers=_auth(tok), json={"subject": "Help", "body": "hi"})
    assert r.status_code == 201
    data = r.json()
    assert data["ticket"]["status"] == TicketStatus.open
    assert data["ticket"]["opened_by"] == "u1"
    # off mode: only the user's opening message, no AI draft.
    assert len(data["messages"]) == 1
    assert data["messages"][0]["is_ai"] is False


def test_open_ticket_returns_user_turn_immediately(client, fresh_store) -> None:
    # Non-blocking: the POST returns the user's turn at once; the AI policy runs
    # OUT OF BAND, so any reply arrives later over SSE and is NOT in this response.
    _set_mode(fresh_store, AIMode.autoresolve)
    api.app.dependency_overrides[api.get_invoke] = _fake_invoke
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post("/tickets", headers=_auth(tok), json={"subject": "S", "body": "q"})
    assert r.status_code == 201
    data = r.json()
    assert data["ticket"]["status"] == TicketStatus.open
    assert [m["is_ai"] for m in data["messages"]] == [False]


# The AI policy itself (run out of band by the API) is tested directly +
# deterministically against the store, by mode.
async def test_ai_policy_draft_only_posts_draft(fresh_store) -> None:
    ticket, _ = await fresh_store.create_ticket(TENANT, subject="S", opened_by="u1", body="q")
    await api._run_ai_policy(
        TENANT, ticket.id, "q", ai_mode=AIMode.draft_only, invoke=_fake_invoke(), store=fresh_store
    )
    msgs = await fresh_store.list_messages(TENANT, ticket.id)
    ai = [m for m in msgs if m.is_ai]
    assert len(ai) == 1 and ai[0].author_sub == "ai"
    assert (await fresh_store.get_ticket(TENANT, ticket.id)).status == TicketStatus.pending_human


async def test_ai_policy_autoresolve_confident_answers_and_resolves(fresh_store) -> None:
    ticket, _ = await fresh_store.create_ticket(TENANT, subject="S", opened_by="u1", body="q")
    await api._run_ai_policy(
        TENANT, ticket.id, "q", ai_mode=AIMode.autoresolve, invoke=_fake_invoke(), store=fresh_store
    )
    msgs = await fresh_store.list_messages(TENANT, ticket.id)
    assert any(m.is_ai for m in msgs)
    assert (await fresh_store.get_ticket(TENANT, ticket.id)).status == TicketStatus.resolved


async def test_ai_policy_autoresolve_unconfident_does_not_answer(fresh_store) -> None:
    # Below the confidence threshold → do NOT auto-answer the user; hand to a human.
    ticket, _ = await fresh_store.create_ticket(TENANT, subject="S", opened_by="u1", body="q")
    await api._run_ai_policy(
        TENANT,
        ticket.id,
        "q",
        ai_mode=AIMode.autoresolve,
        invoke=_fake_invoke(confident=False),
        store=fresh_store,
    )
    msgs = await fresh_store.list_messages(TENANT, ticket.id)
    assert not any(m.is_ai for m in msgs)
    assert (await fresh_store.get_ticket(TENANT, ticket.id)).status == TicketStatus.pending_human


def test_my_tickets_only_own(client, fresh_store) -> None:
    tok1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tok2 = _mint(TENANT, SECRET, sub="u2", role="user")
    client.post("/tickets", headers=_auth(tok1), json={"subject": "A", "body": "a"})
    client.post("/tickets", headers=_auth(tok2), json={"subject": "B", "body": "b"})
    mine = client.get("/tickets/mine", headers=_auth(tok1)).json()
    assert len(mine) == 1 and mine[0]["subject"] == "A"


def test_post_message_own_ticket(client, fresh_store) -> None:
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post(
        "/tickets", headers=_auth(tok), json={"subject": "S", "body": "first"}
    ).json()["ticket"]["id"]
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(tok), json={"body": "second"})
    assert r.status_code == 200
    bodies = [m["body"] for m in r.json()["messages"]]
    assert bodies == ["first", "second"]  # off mode: no AI turn


def test_post_message_foreign_user_404(client, fresh_store) -> None:
    owner = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(owner), json={"subject": "S", "body": "x"}).json()[
        "ticket"
    ]["id"]
    other = _mint(TENANT, SECRET, sub="u2", role="user")
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(other), json={"body": "hey"})
    assert r.status_code == 404


# --- manager gates & happy paths ------------------------------------------


def test_user_cannot_list_all_403(client, fresh_store) -> None:
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    assert client.get("/tickets", headers=_auth(tok)).status_code == 403


def test_manager_cannot_open_ticket_403(client, fresh_store) -> None:
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.post("/tickets", headers=_auth(tok), json={"subject": "S", "body": "x"})
    assert r.status_code == 403


def test_manager_lists_all_tenant_tickets(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    u2 = _mint(TENANT, SECRET, sub="u2", role="user")
    client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"})
    client.post("/tickets", headers=_auth(u2), json={"subject": "B", "body": "b"})
    mgr = _mint(TENANT, SECRET, sub="m1", role="manager")
    all_t = client.get("/tickets", headers=_auth(mgr)).json()
    assert {t["subject"] for t in all_t} == {"A", "B"}


def test_manager_list_filter_by_status(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"}).json()[
        "ticket"
    ]["id"]
    mgr = _mint(TENANT, SECRET, sub="m1", role="manager")
    client.post(f"/tickets/{tid}/reply", headers=_auth(mgr), json={"body": "done"})
    resolved = client.get("/tickets?status=resolved", headers=_auth(mgr)).json()
    assert len(resolved) == 1
    assert client.get("/tickets?status=open", headers=_auth(mgr)).json() == []


def test_manager_reply_resolves(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"}).json()[
        "ticket"
    ]["id"]
    mgr = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.post(f"/tickets/{tid}/reply", headers=_auth(mgr), json={"body": "fixed"})
    assert r.json()["ticket"]["status"] == TicketStatus.resolved
    last = r.json()["messages"][-1]
    assert last["body"] == "fixed" and last["author_sub"] == "m1" and last["is_ai"] is False


def test_manager_close_after_resolve(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"}).json()[
        "ticket"
    ]["id"]
    mgr = _mint(TENANT, SECRET, sub="m1", role="manager")
    client.post(f"/tickets/{tid}/reply", headers=_auth(mgr), json={"body": "fixed"})
    r = client.post(f"/tickets/{tid}/close", headers=_auth(mgr))
    assert r.status_code == 200 and r.json()["status"] == TicketStatus.closed


def test_manager_close_open_ticket_409(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"}).json()[
        "ticket"
    ]["id"]
    mgr = _mint(TENANT, SECRET, sub="m1", role="manager")
    # open -> closed is illegal (must resolve first)
    assert client.post(f"/tickets/{tid}/close", headers=_auth(mgr)).status_code == 409


# --- cross-tenant isolation ----------------------------------------------


def test_manager_cannot_see_other_tenant(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    client.post("/tickets", headers=_auth(u1), json={"subject": "secret", "body": "x"})
    other_mgr = _mint(OTHER_TENANT, OTHER_SECRET, sub="m9", role="manager")
    assert client.get("/tickets", headers=_auth(other_mgr)).json() == []


def test_reply_to_foreign_tenant_ticket_404(client, fresh_store) -> None:
    u1 = _mint(TENANT, SECRET, sub="u1", role="user")
    tid = client.post("/tickets", headers=_auth(u1), json={"subject": "A", "body": "a"}).json()[
        "ticket"
    ]["id"]
    other_mgr = _mint(OTHER_TENANT, OTHER_SECRET, sub="m9", role="manager")
    assert (
        client.post(
            f"/tickets/{tid}/reply", headers=_auth(other_mgr), json={"body": "x"}
        ).status_code
        == 404
    )
