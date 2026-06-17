"""Store Protocol — the persistence boundary, tenant-scoped on every method.

Two implementations satisfy it: InMemoryStore (tests, zero infra) and PgStore
(production, psycopg3). Every method takes `tenant` first and MUST filter by it
so a caller can never read or mutate another tenant's rows — isolation is a
contract of the interface, not an after-thought in the API layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, NamedTuple, Protocol

from ..schemas import Message, Role, SupportReport, Tenant, Ticket, TicketStatus


class StoredMessage(NamedTuple):
    """A message row crossing the Store boundary on upsert_external_ticket.

    A small value object replacing the previous untyped ``dict`` so the seam is
    type-checked. Stays duck-compatible with the legacy ``dict`` shape: callers
    may still pass a plain ``{"body": ..., "author_role": ..., ...}`` mapping and
    both store impls read it via ``_msg_field`` (mapping or attribute access)."""

    body: str
    author_role: Role | str = Role.user
    author_sub: str = "external"
    is_ai: bool = False
    created_at: datetime | None = None


class KbChunkRow(NamedTuple):
    """An embedded KB chunk crossing the Store boundary on upsert_kb_chunks.

    Replaces the positional 4-tuple ``(doc_id, chunk_id, text, embedding)``; being
    a NamedTuple it remains tuple-compatible, so existing callers that build plain
    tuples keep working unchanged while the field names document the contract."""

    doc_id: str
    chunk_id: str
    text: str
    embedding: list[float]


def msg_field(m: StoredMessage | dict[str, Any], name: str, default: Any = None) -> Any:
    """Read a field from a StoredMessage VO or a legacy message dict.

    The boundary accepts both shapes (see upsert_external_ticket); this helper
    is the single place that normalises mapping-vs-attribute access so neither
    store impl branches on the row type."""
    if isinstance(m, dict):
        return m.get(name, default)
    return getattr(m, name, default)


class Store(Protocol):
    def add_tenant(self, tenant: Tenant) -> Tenant:
        """Seed/register a tenant. Used by the composition root and tests to
        provision tenants before any tenant-scoped call. Synchronous: it only
        writes the tenant row (PgStore runs it eagerly on its pool)."""
        ...

    async def get_tenant(self, tenant_id: str) -> Tenant | None: ...

    async def list_tenants(self) -> list[Tenant]:
        """Every registered tenant. Used by the scheduled batch pipeline to run
        analyze + insights per tenant; NOT tenant-scoped (it enumerates them)."""
        ...

    async def create_ticket(
        self, tenant: str, *, subject: str, opened_by: str, body: str
    ) -> tuple[Ticket, Message]:
        """Create an open ticket plus its first (user) message, atomically."""
        ...

    async def get_ticket(self, tenant: str, ticket_id: str) -> Ticket | None:
        """None when the ticket is missing or owned by another tenant."""
        ...

    async def list_tickets(
        self, tenant: str, *, status: TicketStatus | None = None
    ) -> list[Ticket]:
        """Manager view: every ticket of the tenant, optionally by status."""
        ...

    async def list_user_tickets(self, tenant: str, sub: str) -> list[Ticket]:
        """User view: only tickets the user opened."""
        ...

    async def ticket_overview(self, limit: int = 10) -> dict[str, Any]:
        """Cross-tenant ops view: status counts + recent tickets (all tenants).

        For the fleet dashboard's read-only `/admin/overview`; NOT tenant-scoped.
        """
        ...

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
        """None when the ticket is missing / cross-tenant (so we don't leak)."""
        ...

    async def list_messages(self, tenant: str, ticket_id: str) -> list[Message]: ...

    async def set_status(self, tenant: str, ticket_id: str, status: TicketStatus) -> Ticket | None:
        """None when the ticket is missing / cross-tenant."""
        ...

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
        """Idempotent upsert of a product-pushed ticket, keyed by
        (tenant, source, external_id). Replaces the ticket's message thread with
        `messages` (each a StoredMessage VO, or a legacy
        author_role/author_sub/body/is_ai/created_at dict). Returns the stored
        Ticket. NEVER posts an answer back to the product user."""
        ...

    async def list_tickets_for_analysis(
        self, tenant: str, *, only_unclassified: bool = False
    ) -> list[Ticket]:
        """Tickets for the analysis/insights passes. `only_unclassified` keeps
        the draft+intent batch cheap by skipping already-classified rows."""
        ...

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
        """Store helpdesk-derived intent/urgency/category/draft, mark classified.
        None when the ticket is missing / cross-tenant."""
        ...

    async def ticket_stats(self, tenant: str | None = None) -> dict[str, Any]:
        """Raw aggregates for the stats module. tenant=None => combined (fleet).

        Returns {total, by_status, by_category, by_urgency, ratings:[int,...]}.
        """
        ...

    async def save_report(self, report: SupportReport) -> SupportReport: ...

    async def get_latest_report(
        self, tenant: str, scope: str = "tenant"
    ) -> SupportReport | None: ...

    async def list_reports(self, tenant: str, *, limit: int = 20) -> list[SupportReport]: ...

    # --- RAG knowledge base ------------------------------------------------
    async def upsert_kb_chunks(
        self,
        tenant: str,
        kb_namespace: str,
        rows: list[KbChunkRow | tuple[str, str, str, list[float]]],
    ) -> int:
        """Idempotent upsert of embedded KB chunks, keyed by
        (tenant, kb_namespace, doc_id, chunk_id). Each row is a KbChunkRow VO (or
        the legacy positional (doc_id, chunk_id, text, embedding) tuple). Returns
        the number upserted."""
        ...

    async def kb_stats(self, tenant: str | None = None) -> dict[str, int]:
        """Chunk count per kb_namespace (optionally scoped to one tenant)."""
        ...

    async def kb_chunk_count(self) -> int:
        """Total KB chunk count across the DB (cheap, for /metrics.json)."""
        ...
