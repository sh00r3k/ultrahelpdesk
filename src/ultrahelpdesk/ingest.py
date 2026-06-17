"""Webhook ingest: products PUSH ticket events here (the operator's integration
model). This module is the pure, LLM-free core — HMAC verification, status
normalisation per source, and the mapping from a validated `WebhookTicket` into
an idempotent `upsert_external_ticket` call.

draft_only invariant: ingesting a ticket may attach intent+draft (computed here
or passed through from a product's own AI), but the helpdesk NEVER sends an
answer back to a product user — there is no outbound path from this module.

Kept free of FastAPI so it is unit-testable with an InMemoryStore + fixtures and
so the API layer (api.py) is a thin shell that calls `ingest_webhook`.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from agentkit import get_logger

from .events import (
    draft_ready_event,
    hub,
    staff_channel,
    ticket_new_event,
)
from .schemas import (
    Role,
    TicketStatus,
    WebhookEvent,
    WebhookMessage,
    WebhookTicket,
)
from .store import Store

log = get_logger("ultrahelpdesk.ingest")


class SignatureError(Exception):
    """Raised when the X-Signature HMAC does not match the tenant secret."""


def verify_signature(secret: str, raw_body: bytes, signature: str | None) -> None:
    """Constant-time check of X-Signature = hex HMAC-SHA256(raw_body, secret).

    Raises SignatureError on any mismatch / missing header. The signature is
    computed over the RAW request bytes (not the re-serialised JSON) so the
    product and the helpdesk agree byte-for-byte.
    """
    if not signature:
        raise SignatureError("missing X-Signature header")
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    # tolerate an optional "sha256=" prefix some emitters add
    provided = signature.split("=", 1)[1] if signature.startswith("sha256=") else signature
    if not hmac.compare_digest(expected, provided.strip()):
        raise SignatureError("signature mismatch")


# --- status normalisation -------------------------------------------------

# acme statuses arrive as Russian display names; demo as open/closed.
# Anything not explicitly closed/resolved collapses to open (live) so it shows
# up in the not-ok / unresolved bucket until a human or the product closes it.
_ACME_VPN_STATUS = {
    "новый": TicketStatus.open,
    "в работе": TicketStatus.open,
    "ожидает ответа": TicketStatus.pending_human,
    "решён": TicketStatus.resolved,
    "решен": TicketStatus.resolved,
    "закрыт": TicketStatus.closed,
}


def normalize_status(source: str, raw: str) -> TicketStatus:
    """Map a product's raw status string → the helpdesk TicketStatus enum."""
    s = (raw or "").strip().lower()
    if source == "acme":
        return _ACME_VPN_STATUS.get(s, TicketStatus.open)
    if source == "demo":
        return TicketStatus.closed if s == "closed" else TicketStatus.open
    # generic fallback: accept a value that already matches the enum
    try:
        return TicketStatus(s)
    except ValueError:
        return TicketStatus.open


# --- message mapping ------------------------------------------------------

_AUTHOR_ROLE = {
    "user": (Role.user, False),
    "staff": (Role.manager, False),
    "bot": (Role.manager, True),
    "ai": (Role.manager, True),
}


def _map_messages(
    messages: list[WebhookMessage], opened_by: str = "external"
) -> list[dict[str, Any]]:
    """Map webhook messages to store rows (author_role/author_sub/is_ai).

    A product sends a ROLE token as `author` ("user"/"staff"/"bot"), not an
    identity — so a user turn's `author_sub` would otherwise be the literal word
    "user". A ticket has a single end-user (the opener), so we surface the real
    opener identity (`opened_by`, e.g. their email) on user turns for display;
    staff/AI turns keep their role token (the dashboard labels them anyway).
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role, is_ai = _AUTHOR_ROLE.get(m.author, (Role.user, False))
        author_sub = opened_by if role is Role.user else m.author
        out.append(
            {
                "author_role": role,
                "author_sub": author_sub,
                "body": m.body,
                "is_ai": is_ai,
                "created_at": m.created_at,
            }
        )
    return out


def first_user_message(messages: list[WebhookMessage]) -> str | None:
    """The first non-internal end-user message — what intent/draft analyses."""
    for m in messages:
        if m.author == "user" and not m.is_internal:
            return m.body
    return None


# --- ingest ----------------------------------------------------------------


async def ingest_webhook(store: Store, tenant: str, payload: WebhookTicket) -> str:
    """Idempotently upsert a pushed ticket; return its helpdesk ticket id.

    If `product_ai` is present (demo already triaged), we store its category
    + suggested_reply as external_category + draft and mark classified=True — we
    do NOT re-draft what the product already drafted. Otherwise the ticket lands
    unclassified and the draft+intent batch (analysis.py) picks it up later.
    """
    status = normalize_status(tenant, payload.status)
    opener = payload.opened_by or "external"
    msgs = _map_messages(payload.messages, opener)

    draft: str | None = None
    external_category = payload.category
    classified = False
    pai = payload.product_ai
    if pai is not None:
        # passthrough: trust the product's own triage, never re-draft
        if pai.suggested_reply:
            draft = pai.suggested_reply
        if pai.category:
            external_category = pai.category
        classified = True
        log.debug("ingest.product_ai_passthrough", tenant=tenant, external_id=payload.external_id)

    ticket = await store.upsert_external_ticket(
        tenant,
        source=tenant,
        external_id=payload.external_id,
        subject=payload.subject,
        status=status,
        external_status=payload.status or None,
        external_category=external_category,
        rating=payload.rating,
        opened_by=opener,
        created_at=payload.created_at,
        updated_at=payload.updated_at,
        messages=msgs,  # type: ignore[arg-type]  # list[dict] invariance vs Sequence (Phase-3 strict)
        draft=draft,
        classified=classified,
        first_user_message=first_user_message(payload.messages),
    )
    # Realtime operator feed: a freshly-created ticket pops on the staff stream,
    # and if the product already drafted (product_ai passthrough) the draft is
    # pushed for review immediately. `created` is the only event that mints a new
    # ticket; updates/messages re-upsert the same row so we don't re-announce it.
    if payload.event is WebhookEvent.created:
        hub.publish_threadsafe(
            staff_channel(tenant), ticket_new_event(tenant, ticket.model_dump(mode="json"))
        )
    if draft is not None:
        hub.publish_threadsafe(
            staff_channel(tenant),
            draft_ready_event(
                tenant,
                ticket.id,
                draft=draft,
                intent=ticket.intent,
                urgency=ticket.urgency,
                category=external_category,
            ),
        )
    return ticket.id
