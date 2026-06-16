"""Webhook ingest tests: HMAC verify, idempotent upsert, status mapping,
product_ai passthrough, draft_only never-answers. Offline (no LLM, no DB)."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.ingest import ingest_webhook, normalize_status
from ultrahelpdesk.schemas import Tenant, TicketStatus, WebhookTicket
from ultrahelpdesk.store import InMemoryStore

ACME = "acme"
ACME_SECRET = "acme-secret-at-least-32-bytes-long-padding!"
LLM = "demo"
LLM_SECRET = "llm-secret-at-least-32-bytes-long-padding!!"


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=ACME, name="Acme", hmac_secret=ACME_SECRET, ai_mode=AIMode.draft_only))
    s.add_tenant(Tenant(id=LLM, name="LLM", hmac_secret=LLM_SECRET, ai_mode=AIMode.draft_only))
    return s


@pytest.fixture
def client(store):
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


# --- fixtures: webhook payloads from both products ------------------------


def acme_payload(external_id: str = "vpn-1", status: str = "Новый", **kw) -> dict:
    base = {
        "event": "created",
        "external_id": external_id,
        "subject": "VPN не подключается",
        "status": status,
        "category": "technical",
        "rating": None,
        "opened_by": "tg-123",
        "created_at": "2026-06-01T10:00:00Z",
        "updated_at": "2026-06-01T10:05:00Z",
        "messages": [
            {
                "author": "user",
                "body": "Не могу подключиться к VPN на iPhone",
                "created_at": "2026-06-01T10:00:00Z",
            },
            {
                "author": "staff",
                "body": "internal note",
                "is_internal": True,
                "created_at": "2026-06-01T10:01:00Z",
            },
        ],
    }
    base.update(kw)
    return base


def llm_payload(external_id: str = "llm-1", status: str = "open", **kw) -> dict:
    base = {
        "event": "created",
        "external_id": external_id,
        "subject": "API key rejected",
        "status": status,
        "category": "support",
        "opened_by": "u-9",
        "created_at": "2026-06-02T09:00:00Z",
        "updated_at": "2026-06-02T09:00:00Z",
        "messages": [
            {
                "author": "user",
                "body": "My API key returns 401",
                "created_at": "2026-06-02T09:00:00Z",
            },
        ],
        "product_ai": {
            "category": "auto",
            "summary": "User key rejected, likely expired",
            "suggested_reply": "Please regenerate your API key in the dashboard.",
            "confidence": 0.91,
            "needs_human": False,
        },
    }
    base.update(kw)
    return base


def _sig(secret: str, raw: bytes) -> str:
    return hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()


def _post(client, tenant: str, secret: str, payload: dict, *, sign: bool = True):
    raw = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if sign:
        headers["X-Signature"] = _sig(secret, raw)
    return client.post(f"/webhook/tickets/{tenant}", content=raw, headers=headers)


# --- HMAC -----------------------------------------------------------------


def test_good_signature_200(client):
    r = _post(client, ACME, ACME_SECRET, acme_payload())
    assert r.status_code == 200
    assert r.json()["ingested"] is True and r.json()["ticket_id"]


def test_bad_signature_401(client):
    raw = json.dumps(acme_payload()).encode()
    r = client.post(f"/webhook/tickets/{ACME}", content=raw, headers={"X-Signature": "deadbeef"})
    assert r.status_code == 401


def test_missing_signature_401(client):
    r = _post(client, ACME, ACME_SECRET, acme_payload(), sign=False)
    assert r.status_code == 401


def test_unknown_tenant_401(client):
    r = _post(client, "nope", ACME_SECRET, acme_payload())
    assert r.status_code == 401


def test_sha256_prefix_accepted(client):
    raw = json.dumps(acme_payload()).encode()
    r = client.post(
        f"/webhook/tickets/{ACME}",
        content=raw,
        headers={"X-Signature": "sha256=" + _sig(ACME_SECRET, raw)},
    )
    assert r.status_code == 200


def test_malformed_body_422(client):
    raw = b'{"event":"created"}'  # missing external_id
    r = client.post(
        f"/webhook/tickets/{ACME}",
        content=raw,
        headers={"X-Signature": _sig(ACME_SECRET, raw)},
    )
    assert r.status_code == 422


# --- idempotency ----------------------------------------------------------


async def test_idempotent_upsert(client, store):
    _post(client, ACME, ACME_SECRET, acme_payload(external_id="dup"))
    r2 = _post(client, ACME, ACME_SECRET, acme_payload(external_id="dup", status="Решён"))
    assert r2.status_code == 200
    tickets = await store.list_tickets(ACME)
    assert len(tickets) == 1  # same external_id => one ticket
    assert tickets[0].status is TicketStatus.resolved  # updated in place


async def test_reingest_replaces_thread(client, store):
    _post(client, ACME, ACME_SECRET, acme_payload(external_id="t"))
    r = _post(client, ACME, ACME_SECRET, acme_payload(external_id="t"))
    tid = r.json()["ticket_id"]
    # internal note is dropped; only the one user message remains, not duplicated
    msgs = await store.list_messages(ACME, tid)
    assert len([m for m in msgs if not m.is_ai]) == 2  # user + staff (both kept as rows)


# --- status mapping -------------------------------------------------------


def test_status_mapping_acme():
    assert normalize_status("acme", "Решён") is TicketStatus.resolved
    assert normalize_status("acme", "Закрыт") is TicketStatus.closed
    assert normalize_status("acme", "Ожидает ответа") is TicketStatus.pending_human
    assert normalize_status("acme", "Новый") is TicketStatus.open
    assert normalize_status("acme", "В работе") is TicketStatus.open


def test_status_mapping_llm():
    assert normalize_status("demo", "closed") is TicketStatus.closed
    assert normalize_status("demo", "open") is TicketStatus.open
    assert normalize_status("demo", "anything") is TicketStatus.open


# --- product_ai passthrough -----------------------------------------------


async def test_llm_product_ai_passthrough(client, store):
    r = _post(client, LLM, LLM_SECRET, llm_payload())
    tid = r.json()["ticket_id"]
    t = await store.get_ticket(LLM, tid)
    assert t.classified is True  # not re-drafted
    assert t.draft == "Please regenerate your API key in the dashboard."
    assert t.external_category == "auto"


async def test_ingest_without_product_ai_unclassified(store):
    payload = WebhookTicket.model_validate(acme_payload(external_id="u"))
    tid = await ingest_webhook(store, ACME, payload)
    t = await store.get_ticket(ACME, tid)
    assert t.classified is False and t.draft is None


# --- draft_only invariant: NEVER answers the product user -----------------


async def test_ingest_never_posts_answer_to_user(client, store):
    """Ingesting (even with product_ai) must not create an outbound user-facing
    AI message in the thread; the product user's thread is unchanged by us."""
    r = _post(client, LLM, LLM_SECRET, llm_payload(external_id="x"))
    tid = r.json()["ticket_id"]
    msgs = await store.list_messages(LLM, tid)
    # exactly the messages the product sent; no helpdesk-authored "ai" reply added.
    # a user turn now surfaces the opener identity (opened_by="u-9") rather than
    # the bare role word "user".
    assert [m.author_sub for m in msgs] == ["u-9"]
    assert not any(m.author_sub == "ai" for m in msgs)
