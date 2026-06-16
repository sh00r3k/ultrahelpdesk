"""Adversarial red-team for the role gates (dimension: role gates).

Goal: BREAK the gating. Confirm 403 for cross-role access, 404 (not 403/leak)
for foreign/non-own tickets, and 401 for missing/malformed auth. Also prove the
gate is dependency-enforced (fires BEFORE body validation / handler logic) and
that a forged role claim can't escalate past the HMAC signature.

A PASSING test here means the defense holds; a FAILING test reveals a hole.
"""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.schemas import Tenant

TENANT = "acme-sec"
SECRET = "sec-secret-padded-to-thirty-two-bytes!!"
OTHER = "other-sec"
OTHER_SECRET = "other-secret-padded-thirty-two-bytes!!!"


def _mint(
    tenant: str, secret: str, *, sub: str, role: str, exp_in: int = 300, alg: str = "HS256"
) -> str:
    payload = {
        "iss": tenant,
        "sub": sub,
        "role": role,
        "exp": int(time.time()) + exp_in,
    }
    return jwt.encode(payload, secret, algorithm=alg)


@pytest.fixture
def store():
    s = api.InMemoryStore()
    s.add_tenant(Tenant(id=TENANT, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.off))
    s.add_tenant(Tenant(id=OTHER, name="Other", hmac_secret=OTHER_SECRET, ai_mode=AIMode.off))
    api.app.dependency_overrides[api.get_store] = lambda: s
    yield s
    api.app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(api.app)


def _h(tok: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {tok}"}


async def _open_ticket(store, *, opened_by: str = "u1", tenant: str = TENANT):
    tkt, _ = await store.create_ticket(tenant, subject="s", opened_by=opened_by, body="b")
    return tkt


# --- user token hitting manager-only endpoints -> 403 ---------------------


def test_user_cannot_list_all_tickets(store, client):
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.get("/tickets", headers=_h(tok))
    assert r.status_code == 403, r.text


async def test_user_cannot_reply(store, client):
    tkt = await _open_ticket(store)
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post(f"/tickets/{tkt.id}/reply", json={"body": "hi"}, headers=_h(tok))
    assert r.status_code == 403, r.text


async def test_user_cannot_close(store, client):
    tkt = await _open_ticket(store)
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post(f"/tickets/{tkt.id}/close", headers=_h(tok))
    assert r.status_code == 403, r.text


# --- manager token hitting user-only endpoints -> 403 ---------------------


def test_manager_cannot_open_ticket(store, client):
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.post("/tickets", json={"subject": "s", "body": "b"}, headers=_h(tok))
    assert r.status_code == 403, r.text


def test_manager_cannot_list_mine(store, client):
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.get("/tickets/mine", headers=_h(tok))
    assert r.status_code == 403, r.text


async def test_manager_cannot_post_user_message(store, client):
    tkt = await _open_ticket(store)
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.post(f"/tickets/{tkt.id}/messages", json={"body": "x"}, headers=_h(tok))
    assert r.status_code == 403, r.text


# --- gate must fire BEFORE body validation (dependency-enforced, not ad hoc) ---


async def test_user_reply_403_even_with_invalid_body(store, client):
    """If the role gate were inside the handler after parsing, a missing body
    would surface a 422 first. A dependency gate must 403 regardless of body."""
    tkt = await _open_ticket(store)
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post(f"/tickets/{tkt.id}/reply", json={}, headers=_h(tok))
    assert r.status_code == 403, r.text


def test_manager_open_403_even_with_invalid_body(store, client):
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    r = client.post("/tickets", json={}, headers=_h(tok))
    assert r.status_code == 403, r.text


def test_user_close_nonexistent_ticket_still_403(store, client):
    """Role gate must precede the existence/404 check: a user closing a ticket
    that doesn't exist should get 403, never 404."""
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post("/tickets/does-not-exist/close", headers=_h(tok))
    assert r.status_code == 403, r.text


# --- user posting to a ticket they do not own -> 404 (no leak) ------------


async def test_user_post_message_to_foreign_users_ticket_404(store, client):
    tkt = await _open_ticket(store, opened_by="u1")
    intruder = _mint(TENANT, SECRET, sub="u2", role="user")
    r = client.post(f"/tickets/{tkt.id}/messages", json={"body": "x"}, headers=_h(intruder))
    assert r.status_code == 404, r.text


async def test_user_post_message_to_cross_tenant_ticket_404(store, client):
    tkt = await _open_ticket(store, opened_by="u1", tenant=OTHER)
    attacker = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.post(f"/tickets/{tkt.id}/messages", json={"body": "x"}, headers=_h(attacker))
    assert r.status_code == 404, r.text


# --- no token / malformed Authorization -> 401 ---------------------------


def test_no_auth_header_401(store, client):
    assert client.get("/tickets", headers={}).status_code == 401
    assert client.get("/tickets/mine", headers={}).status_code == 401
    assert client.post("/tickets", json={"subject": "s", "body": "b"}).status_code == 401


def test_malformed_authorization_schemes_401(store, client):
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    for hv in ("", "Bearer", "Basic abc", f"Token {tok}", tok, f"bearer{tok}"):
        r = client.get("/tickets/mine", headers={"Authorization": hv})
        assert r.status_code == 401, f"{hv!r} -> {r.status_code}"


def test_empty_bearer_token_401(store, client):
    r = client.get("/tickets/mine", headers={"Authorization": "Bearer    "})
    assert r.status_code == 401, r.text


# --- role-claim forgery cannot escalate past the HMAC signature -----------


def test_forged_role_claim_with_wrong_secret_is_401(store, client):
    """Attacker mints a manager token but signs with the wrong secret: must be
    rejected at signature verification (401), never honored as manager."""
    forged = _mint(TENANT, "attacker-guess-padded-thirty-two-byt!", sub="x", role="manager")
    r = client.get("/tickets", headers=_h(forged))
    assert r.status_code == 401, r.text


def test_alg_none_unsigned_manager_token_rejected(store, client):
    """alg=none token claiming manager must not pass the gate."""
    tok = jwt.encode(
        {"iss": TENANT, "sub": "x", "role": "manager", "exp": int(time.time()) + 300},
        key="",
        algorithm="none",
    )
    r = client.get("/tickets", headers=_h(tok))
    assert r.status_code == 401, r.text


def test_invalid_role_value_not_treated_as_manager(store, client):
    """A token with an out-of-enum role (e.g. 'admin') must be 401 at auth, not
    silently granted a privileged path."""
    tok = _mint(TENANT, SECRET, sub="x", role="admin")
    assert client.get("/tickets", headers=_h(tok)).status_code == 401
    assert (
        client.post("/tickets", json={"subject": "s", "body": "b"}, headers=_h(tok)).status_code
        == 401
    )


# --- positive controls: correct role does pass the gate -------------------


def test_manager_list_all_tickets_ok(store, client):
    tok = _mint(TENANT, SECRET, sub="m1", role="manager")
    assert client.get("/tickets", headers=_h(tok)).status_code == 200


def test_user_list_mine_ok(store, client):
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    assert client.get("/tickets/mine", headers=_h(tok)).status_code == 200


def test_case_insensitive_bearer_scheme_accepted(store, client):
    """Handler lowercases the scheme; 'bearer ' (lowercase) with valid token must
    still authenticate (and gate on role), proving the gate not the scheme is the
    barrier. Use correct role so a pass means the token was honored."""
    tok = _mint(TENANT, SECRET, sub="u1", role="user")
    r = client.get("/tickets/mine", headers={"Authorization": f"bearer {tok}"})
    assert r.status_code == 200, r.text
