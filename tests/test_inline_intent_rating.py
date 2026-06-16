"""Inline-intent persistence (Plan §2) + avg_rating regression (Plan §3).

Inline intent: a live widget message (open_ticket / post_message) under draft_only
must stamp intent/urgency/category + a draft onto the ticket ROW at the same time
the draft is attached — so the staff console shows badges immediately, not only
after the nightly batch. The draft_only invariant must hold: an AI draft exists but
is NEVER sent to the user as a user-facing turn (it is an is_ai/author=ai message
for operator review, and no message is authored AS the user by the AI).

avg_rating regression: a webhook carrying a CSAT rating must flow into stats
(avg_csat), and a later rating-less event must NOT wipe a previously-captured rating.
All offline (fake invoke, InMemoryStore, no LLM/DB)."""

from __future__ import annotations

import hashlib
import hmac
import json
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
    WebhookTicket,
)
from ultrahelpdesk.stats import tenant_stats
from ultrahelpdesk.store import InMemoryStore

TENANT = "acme"
SECRET = "dev-secret-key-at-least-32-bytes-long!"


def _mint(sub: str, role: str) -> str:
    return jwt.encode(
        {"iss": TENANT, "sub": sub, "role": role, "exp": int(time.time()) + 300},
        SECRET,
        algorithm="HS256",
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _fake_invoke():
    """Canned classify+resolve: how_to / medium urgency / confident answer."""

    async def _invoke(text: str) -> TicketResult:
        return TicketResult(
            ticket_id="tkt_fake",
            classification=Classification(
                category=Category.billing,
                urgency=Urgency.high,
                language="en",
                needs_human=False,
            ),
            resolution=Resolution(
                answer="Draft: check your invoice settings.", confident=True, confidence=0.9
            ),
        )

    return _invoke


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=TENANT, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
    return s


@pytest.fixture
def client(store):
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    api.app.dependency_overrides[api.get_invoke] = _fake_invoke
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


# --- inline intent on open_ticket -----------------------------------------


async def test_open_ticket_persists_intent_inline(client, store):
    tok = _mint("u1", "user")
    r = client.post(
        "/tickets", headers=_auth(tok), json={"subject": "Billing", "body": "I was double charged"}
    )
    assert r.status_code == 201
    tid = r.json()["ticket"]["id"]
    # The ticket ROW carries triage immediately (read straight from the store).
    t = await store.get_ticket(TENANT, tid)
    assert t.intent == "billing"  # _intent_label: category, no +human
    assert t.urgency == "high"
    assert t.external_category == "billing"
    assert t.classified is True
    assert t.draft == "Draft: check your invoice settings."
    # draft_only: ticket waits for a human.
    assert t.status is TicketStatus.pending_human


def test_open_ticket_staff_view_shows_badges_immediately(client, store):
    """The manager StaffTicketView surfaces intent/urgency/category right after the
    user opened the ticket — no batch analyze needed."""
    utok = _mint("u1", "user")
    tid = client.post(
        "/tickets", headers=_auth(utok), json={"subject": "S", "body": "charge issue"}
    ).json()["ticket"]["id"]
    mtok = _mint("mgr", "manager")
    view = client.get(f"/tickets/{tid}", headers=_auth(mtok)).json()
    assert view["intent"] == "billing"
    assert view["urgency"] == "high"
    assert view["category"] == "billing"
    assert view["draft"] == "Draft: check your invoice settings."


async def test_open_ticket_draft_not_sent_as_user_turn(store):
    """draft_only invariant: the AI draft is an is_ai/author=ai message (posted out
    of band by the AI policy), and NO message is authored as the user by the AI.
    The user's own turn is the only non-ai message."""
    ticket, _ = await store.create_ticket(
        TENANT, subject="S", opened_by="u1", body="charge issue"
    )
    await api._run_ai_policy(
        TENANT,
        ticket.id,
        "charge issue",
        ai_mode=AIMode.draft_only,
        invoke=_fake_invoke(),
        store=store,
    )
    msgs = await store.list_messages(TENANT, ticket.id)
    ai = [m for m in msgs if m.is_ai]
    user = [m for m in msgs if not m.is_ai]
    assert len(ai) == 1 and ai[0].author_sub == "ai"
    assert [m.author_sub for m in user] == ["u1"]  # only the real user turn
    # no AI message is masqueraded as the user
    assert not any(m.is_ai and m.author_sub == "u1" for m in msgs)


# --- inline intent on post_message ----------------------------------------


async def test_post_message_persists_intent_inline(client, store):
    tok = _mint("u1", "user")
    tid = client.post(
        "/tickets", headers=_auth(tok), json={"subject": "S", "body": "hello"}
    ).json()["ticket"]["id"]
    # Second live message drives the orchestrator; intent must land on the row.
    r = client.post(
        f"/tickets/{tid}/messages", headers=_auth(tok), json={"body": "still double charged"}
    )
    assert r.status_code == 200
    t = await store.get_ticket(TENANT, tid)
    assert t.intent == "billing"
    assert t.urgency == "high"
    assert t.external_category == "billing"
    assert t.classified is True
    assert t.draft == "Draft: check your invoice settings."


async def test_post_message_draft_present_not_sent_to_user(client, store):
    tok = _mint("u1", "user")
    tid = client.post(
        "/tickets", headers=_auth(tok), json={"subject": "S", "body": "hello"}
    ).json()["ticket"]["id"]
    r = client.post(f"/tickets/{tid}/messages", headers=_auth(tok), json={"body": "more detail"})
    msgs = r.json()["messages"]
    ai = [m for m in msgs if m["is_ai"]]
    # an AI DRAFT exists (author=ai) but is never an is_ai message authored as u1
    assert ai and all(m["author_sub"] == "ai" for m in ai)
    assert not any(m["is_ai"] and m["author_sub"] == "u1" for m in msgs)
    # the ticket holds a draft for operator review
    assert (await store.get_ticket(TENANT, tid)).draft == "Draft: check your invoice settings."


# --- avg_rating / avg_csat regression -------------------------------------

ACME = "acme"
ACME_SECRET = "acme-secret-at-least-32-bytes-long-padding!"


@pytest.fixture
def rating_store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=ACME, name="Acme", hmac_secret=ACME_SECRET, ai_mode=AIMode.draft_only))
    return s


@pytest.fixture
def rating_client(rating_store):
    old = api.store
    api.store = rating_store
    api.app.dependency_overrides[api.get_store] = lambda: rating_store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


def _sig(secret: str, raw: bytes) -> str:
    return hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()


def _post_webhook(client, tenant: str, secret: str, payload: dict):
    raw = json.dumps(payload).encode()
    return client.post(
        f"/webhook/tickets/{tenant}",
        content=raw,
        headers={"Content-Type": "application/json", "X-Signature": _sig(secret, raw)},
    )


def _payload(ext: str, status: str, *, event: str = "created", rating=None) -> dict:
    return {
        "event": event,
        "external_id": ext,
        "subject": "VPN issue",
        "status": status,
        "category": "technical",
        "rating": rating,
        "opened_by": "tg-1",
        "created_at": "2026-06-01T10:00:00Z",
        "updated_at": "2026-06-01T10:05:00Z",
        "messages": [{"author": "user", "body": "broken", "created_at": "2026-06-01T10:00:00Z"}],
    }


async def test_webhook_rating_flows_into_avg_csat(rating_client, rating_store):
    """A webhook carrying a rating must surface in stats.avg_csat (the e2e gap)."""
    r = _post_webhook(rating_client, ACME, ACME_SECRET, _payload("vpn-1", "Решён", rating=5))
    assert r.status_code == 200
    stats = await tenant_stats(rating_store, ACME)
    assert stats.avg_csat == 5.0


async def test_rating_is_sticky_across_later_events(rating_client, rating_store):
    """Regression: a later rating-less event (e.g. a `message`) must NOT wipe a
    previously-captured rating, else avg_csat reads null though a rating was sent."""
    # First: closed with CSAT 4.
    _post_webhook(rating_client, ACME, ACME_SECRET, _payload("vpn-2", "Решён", rating=4))
    assert (await tenant_stats(rating_store, ACME)).avg_csat == 4.0
    # Then a follow-up `message` event whose snapshot has no rating yet.
    _post_webhook(
        rating_client, ACME, ACME_SECRET, _payload("vpn-2", "Решён", event="message", rating=None)
    )
    # avg_csat must still reflect the original rating, not be wiped to null.
    assert (await tenant_stats(rating_store, ACME)).avg_csat == 4.0
    t = (await rating_store.list_tickets(ACME))[0]
    assert t.rating == 4


async def test_rating_updates_when_new_rating_sent(rating_client, rating_store):
    """A new non-null rating still overrides the old one (sticky != frozen)."""
    _post_webhook(rating_client, ACME, ACME_SECRET, _payload("vpn-3", "Решён", rating=2))
    _post_webhook(
        rating_client, ACME, ACME_SECRET, _payload("vpn-3", "Решён", event="updated", rating=5)
    )
    assert (await rating_store.list_tickets(ACME))[0].rating == 5


async def test_ingest_rating_direct_upsert(rating_store):
    """Direct ingest (no HTTP) also persists rating for stats."""
    from ultrahelpdesk.ingest import ingest_webhook

    payload = WebhookTicket.model_validate(_payload("vpn-4", "Решён", rating=3))
    await ingest_webhook(rating_store, ACME, payload)
    assert (await rating_store.ticket_stats(ACME))["ratings"] == [3]
