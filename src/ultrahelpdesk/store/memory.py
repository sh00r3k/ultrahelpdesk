"""Dict-backed Store for tests and local dev — no Postgres, no infra.

Tenancy isolation funnels through one private helper, `_owned`, so every read
or mutation re-checks tenant ownership in a single place; a method can only act
on a ticket after `_owned` confirms it belongs to the caller's tenant.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ..schemas import Message, Role, SupportReport, Tenant, Ticket, TicketStatus
from .base import KbChunkRow, StoredMessage, msg_field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id() -> str:
    return uuid4().hex


class InMemoryStore:
    """In-memory Store implementation. Seed tenants via `add_tenant`."""

    def __init__(self) -> None:
        self._tenants: dict[str, Tenant] = {}
        self._tickets: dict[str, Ticket] = {}
        self._messages: dict[str, list[Message]] = {}  # ticket_id -> ordered msgs
        # idempotency index for ingested tickets: (tenant, source, external_id)
        self._external: dict[tuple[str, str, str], str] = {}  # -> ticket_id
        self._reports: dict[str, SupportReport] = {}
        # KB chunks keyed by (tenant, kb_namespace, doc_id, chunk_id) for
        # idempotent upsert; value carries (text, embedding). Mirrors PgStore so
        # the ingest pipeline + /admin/kb/* are testable with zero infra.
        self._kb: dict[tuple[str, str, str, str], tuple[str, list[float]]] = {}

    # --- seeding -----------------------------------------------------------
    def add_tenant(self, tenant: Tenant) -> Tenant:
        self._tenants[tenant.id] = tenant
        return tenant

    # --- isolation gate ----------------------------------------------------
    def _owned(self, tenant: str, ticket_id: str) -> Ticket | None:
        """The ONLY place tenant ownership is checked; returns the row or None."""
        t = self._tickets.get(ticket_id)
        if t is None or t.tenant_id != tenant:
            return None
        return t

    # --- tenants -----------------------------------------------------------
    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        return self._tenants.get(tenant_id)

    async def list_tenants(self) -> list[Tenant]:
        return sorted(self._tenants.values(), key=lambda t: t.id)

    # --- tickets -----------------------------------------------------------
    async def create_ticket(
        self, tenant: str, *, subject: str, opened_by: str, body: str
    ) -> tuple[Ticket, Message]:
        now = _now()
        ticket = Ticket(
            id=_id(),
            tenant_id=tenant,
            subject=subject,
            status=TicketStatus.open,
            opened_by=opened_by,
            created_at=now,
            updated_at=now,
        )
        self._tickets[ticket.id] = ticket
        msg = Message(
            id=_id(),
            ticket_id=ticket.id,
            author_role=Role.user,
            author_sub=opened_by,
            body=body,
            is_ai=False,
            created_at=now,
        )
        self._messages[ticket.id] = [msg]
        return ticket, msg

    async def get_ticket(self, tenant: str, ticket_id: str) -> Ticket | None:
        return self._owned(tenant, ticket_id)

    async def list_tickets(
        self, tenant: str, *, status: TicketStatus | None = None
    ) -> list[Ticket]:
        out = [t for t in self._tickets.values() if t.tenant_id == tenant]
        if status is not None:
            out = [t for t in out if t.status == status]
        out.sort(key=lambda t: t.created_at)
        return out

    async def ticket_overview(self, limit: int = 10) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for t in self._tickets.values():
            counts[t.status.value] = counts.get(t.status.value, 0) + 1
        recent = sorted(self._tickets.values(), key=lambda t: t.created_at, reverse=True)[:limit]
        return {
            "counts": counts,
            "recent": [
                {
                    "id": t.id,
                    "tenant_id": t.tenant_id,
                    "subject": t.subject,
                    "status": t.status.value,
                    "opened_by": t.opened_by,
                    "intent": t.intent,
                    "urgency": t.urgency,
                    "external_category": t.external_category,
                    "draft": t.draft,
                    "classified": t.classified,
                    "updated_at": t.updated_at,
                }
                for t in recent
            ],
        }

    async def list_user_tickets(self, tenant: str, sub: str) -> list[Ticket]:
        out = [t for t in self._tickets.values() if t.tenant_id == tenant and t.opened_by == sub]
        out.sort(key=lambda t: t.created_at)
        return out

    # --- messages ----------------------------------------------------------
    async def add_message(
        self,
        tenant: str,
        ticket_id: str,
        *,
        author_role: Role,
        author_sub: str,
        body: str,
        is_ai: bool = False,
    ) -> Message | None:
        ticket = self._owned(tenant, ticket_id)
        if ticket is None:
            return None
        msg = Message(
            id=_id(),
            ticket_id=ticket_id,
            author_role=author_role,
            author_sub=author_sub,
            body=body,
            is_ai=is_ai,
            created_at=_now(),
        )
        self._messages[ticket_id].append(msg)
        # touch updated_at so listings reflect activity
        self._tickets[ticket_id] = ticket.model_copy(update={"updated_at": msg.created_at})
        return msg

    async def list_messages(self, tenant: str, ticket_id: str) -> list[Message]:
        if self._owned(tenant, ticket_id) is None:
            return []
        return list(self._messages.get(ticket_id, []))

    # --- status ------------------------------------------------------------
    async def set_status(self, tenant: str, ticket_id: str, status: TicketStatus) -> Ticket | None:
        ticket = self._owned(tenant, ticket_id)
        if ticket is None:
            return None
        updated = ticket.model_copy(update={"status": status, "updated_at": _now()})
        self._tickets[ticket_id] = updated
        return updated

    # --- support-intelligence ----------------------------------------------
    async def upsert_external_ticket(
        self,
        tenant: str,
        *,
        source: str,
        external_id: str,
        subject: str,
        status: TicketStatus,
        external_status: str | None = None,
        external_category: str | None = None,
        rating: int | None = None,
        opened_by: str = "external",
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
        messages: list[StoredMessage | dict[str, Any]] | None = None,
        draft: str | None = None,
        classified: bool = False,
        first_user_message: str | None = None,
    ) -> Ticket:
        key = (tenant, source, external_id)
        now = _now()
        existing_id = self._external.get(key)
        fields = {
            "tenant_id": tenant,
            "subject": subject or "(no subject)",
            "status": status,
            "opened_by": opened_by,
            "source": source,
            "external_id": external_id,
            "external_status": external_status,
            "external_category": external_category,
            "rating": rating,
            "updated_at": updated_at or now,
        }
        if existing_id and existing_id in self._tickets:
            prev = self._tickets[existing_id]
            # preserve a helpdesk-computed draft/classification unless a new one given
            update = dict(fields)
            # opened_by: a real opener identity (e.g. an email) overwrites the
            # generic "external" placeholder, but a generic value never clobbers a
            # captured identity (mirrors the pg store's CASE guard).
            if opened_by in (None, "", "external"):
                update["opened_by"] = prev.opened_by
            if draft is not None:
                update["draft"] = draft
            if classified:
                update["classified"] = True
            # CSAT is sticky: a product fires `message`/`updated` events whose
            # snapshot may not carry the rating yet (it's captured later). A new
            # event with rating=None must NOT wipe a previously-captured rating —
            # else avg_csat reads null even though a rating was sent. Keep the old
            # rating unless the new event carries a non-null one (COALESCE).
            if rating is None:
                update["rating"] = prev.rating
            ticket = prev.model_copy(update=update)
        else:
            ticket = Ticket(
                id=_id(),
                created_at=created_at or now,
                draft=draft,
                classified=classified,
                **fields,  # type: ignore[arg-type]  # heterogeneous row dict -> typed model (Phase-3 strict: TypedDict)
            )
            self._external[key] = ticket.id
        self._tickets[ticket.id] = ticket
        # replace the thread (idempotent re-ingest of the same external ticket)
        if messages is not None:
            self._messages[ticket.id] = [
                Message(
                    id=_id(),
                    ticket_id=ticket.id,
                    author_role=msg_field(m, "author_role", Role.user),
                    author_sub=msg_field(m, "author_sub", "external"),
                    body=msg_field(m, "body"),
                    is_ai=msg_field(m, "is_ai", False),
                    created_at=msg_field(m, "created_at") or now,
                )
                for m in messages
            ]
        else:
            self._messages.setdefault(ticket.id, [])
        return ticket

    async def list_tickets_for_analysis(
        self, tenant: str, *, only_unclassified: bool = False
    ) -> list[Ticket]:
        out = [t for t in self._tickets.values() if t.tenant_id == tenant]
        if only_unclassified:
            out = [t for t in out if not t.classified]
        out.sort(key=lambda t: t.created_at)
        return out

    async def set_intent_and_draft(
        self,
        tenant: str,
        ticket_id: str,
        *,
        intent: str,
        urgency: str,
        category: str,
        draft: str,
    ) -> Ticket | None:
        ticket = self._owned(tenant, ticket_id)
        if ticket is None:
            return None
        updated = ticket.model_copy(
            update={
                "intent": intent,
                "urgency": urgency,
                "external_category": category,
                "draft": draft,
                "classified": True,
                "updated_at": _now(),
            }
        )
        self._tickets[ticket_id] = updated
        return updated

    async def ticket_stats(self, tenant: str | None = None) -> dict[str, Any]:
        tickets = [t for t in self._tickets.values() if tenant is None or t.tenant_id == tenant]
        by_status: dict[str, int] = {}
        by_category: dict[str, int] = {}
        by_urgency: dict[str, int] = {}
        ratings: list[int] = []
        resolved_states = {TicketStatus.resolved.value, TicketStatus.closed.value}
        unresolved_states = {TicketStatus.open.value, TicketStatus.pending_human.value}
        ok = not_ok = 0
        for t in tickets:
            by_status[t.status.value] = by_status.get(t.status.value, 0) + 1
            cat = t.external_category or "unclassified"
            by_category[cat] = by_category.get(cat, 0) + 1
            urg = t.urgency or "unknown"
            by_urgency[urg] = by_urgency.get(urg, 0) + 1
            if t.rating is not None:
                ratings.append(t.rating)
            # Exact per-ticket ok/not-ok (disjoint, counted once each).
            if t.status.value in resolved_states and (t.rating is None or t.rating >= 4):
                ok += 1
            elif t.status.value in unresolved_states or (t.rating is not None and t.rating <= 2):
                not_ok += 1
        return {
            "total": len(tickets),
            "by_status": by_status,
            "by_category": by_category,
            "by_urgency": by_urgency,
            "ratings": ratings,
            "ok": ok,
            "not_ok": not_ok,
        }

    async def save_report(self, report: SupportReport) -> SupportReport:
        self._reports[report.id] = report
        return report

    async def get_latest_report(self, tenant: str, scope: str = "tenant") -> SupportReport | None:
        candidates = [
            r for r in self._reports.values() if r.tenant_id == tenant and r.scope == scope
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.created_at)

    async def list_reports(self, tenant: str, *, limit: int = 20) -> list[SupportReport]:
        out = [r for r in self._reports.values() if r.tenant_id == tenant]
        out.sort(key=lambda r: r.created_at, reverse=True)
        return out[:limit]

    # --- RAG knowledge base (mirrors PgStore) ------------------------------
    async def upsert_kb_chunks(
        self,
        tenant: str,
        kb_namespace: str,
        rows: list[KbChunkRow | tuple[str, str, str, list[float]]],
    ) -> int:
        """Idempotent upsert keyed by (tenant, ns, doc_id, chunk_id)."""
        for doc_id, chunk_id, text, embedding in rows:
            self._kb[(tenant, kb_namespace, doc_id, chunk_id)] = (text, list(embedding))
        return len(rows)

    async def kb_stats(self, tenant: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t, ns, _doc, _chunk in self._kb:
            if tenant is not None and t != tenant:
                continue
            counts[ns] = counts.get(ns, 0) + 1
        return dict(sorted(counts.items()))

    async def kb_chunk_count(self) -> int:
        return len(self._kb)
