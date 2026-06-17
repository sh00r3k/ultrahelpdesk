"""Postgres-backed Store via SQLAlchemy Core — the production persistence path.

Migrated from raw psycopg3 to **SQLAlchemy 2.x Core** (query builder, NOT the
ORM session/identity map) over the ``postgresql+psycopg`` dialect — psycopg3 is
kept as the DBAPI driver, only query *construction* changed (ADR-0006). Tables
live once in ``store/tables.py`` (one ``MetaData``); ``pgvector.sqlalchemy``'s
``VECTOR(768)`` + ``cosine_distance`` replace the old ``_vector_literal`` hack;
Alembic owns versioned schema for real deployments.

Isolation contract is unchanged and non-negotiable: every statement carries
``WHERE tenant_id == tenant``, ownership is re-checked through ``_owned`` exactly
as in the in-memory version, and the RLS backstop GUC ``app.tenant_id`` is set on
the scoped connection. A connection scoped to one tenant cannot touch another's
rows; cross-tenant/missing access still returns ``None``/empty. Not exercised by
the unit suite (the in-memory store is the test substrate); the ``-m pg`` suite
runs the full contract against real Postgres 16 + pgvector.

``PgStore.create(pool)`` still accepts a psycopg ``AsyncConnectionPool`` (the API
lifespan, CLI, and contract tests own it); the Core ``AsyncEngine`` is built from
that pool's DSN and shares the same database. ``init_schema()`` creates the FULL
schema on a fresh DB — Core ``metadata.create_all`` plus the non-reflectable bits
(``CREATE EXTENSION vector``, the ivfflat index, the partial-unique
``ticket_external_idx``, and the RLS policies) — so a fresh testcontainer gets a
complete schema; Alembic's baseline mirrors it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, cast
from uuid import uuid4

from agentkit import get_logger
from pgvector.psycopg import register_vector_async
from sqlalchemy import event, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from ..schemas import Message, Role, SupportReport, Tenant, Ticket, TicketStatus
from .base import KbChunkRow, StoredMessage, msg_field
from .tables import kb_chunk, message, metadata, support_report, tenant, ticket

log = get_logger("ultrahelpdesk.store.pg")

# Row-level security backstop (SEC-02): defense-in-depth under the app-layer
# WHERE tenant_id predicates. Every tenant-scoped table enables RLS and gets a
# single tenant_isolation policy keyed on the transaction-local GUC
# `app.tenant_id` (set per scoped op via _set_tenant). `current_setting(..., true)`
# returns NULL when the GUC is unset (missing_ok), so an unscoped session sees no
# rows on these tables rather than every tenant's. Intentionally cross-tenant ops
# reads (list_tenants/ticket_overview/kb_chunk_count) deliberately skip the GUC and
# are expected to run under a BYPASSRLS ops role (RLS does not constrain it).
#
# DEPLOYMENT NOTE: RLS does NOT apply to a table's OWNER unless FORCE ROW LEVEL
# SECURITY is set. So the backstop only bites when the app connects as a NON-owner
# role (the intended prod setup: a migration/owner role runs this DDL, a separate
# least-privilege app role serves requests, and a BYPASSRLS ops role runs the
# cross-tenant batch). We do not enable FORCE here because under a single-role dev
# deploy it would also empty the legitimate cross-tenant ops reads; app-layer WHERE
# remains the primary isolation and this is the second line. CREATE POLICY is not
# IF-NOT-EXISTS, so each is dropped-then-created to keep the DDL idempotent.
RLS_DDL = """
ALTER TABLE ticket         ENABLE ROW LEVEL SECURITY;
ALTER TABLE message        ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb_chunk       ENABLE ROW LEVEL SECURITY;
ALTER TABLE support_report ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON ticket;
CREATE POLICY tenant_isolation ON ticket
    USING (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation ON kb_chunk;
CREATE POLICY tenant_isolation ON kb_chunk
    USING (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation ON support_report;
CREATE POLICY tenant_isolation ON support_report
    USING (tenant_id = current_setting('app.tenant_id', true));

-- message has no tenant_id column; it is isolated transitively through its
-- parent ticket (every read joins/prechecks via _owned). The policy ties a
-- message to a ticket visible under the current tenant GUC.
DROP POLICY IF EXISTS tenant_isolation ON message;
CREATE POLICY tenant_isolation ON message
    USING (EXISTS (
        SELECT 1 FROM ticket t
        WHERE t.id = message.ticket_id
          AND t.tenant_id = current_setting('app.tenant_id', true)
    ));
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id() -> str:
    return uuid4().hex


def _to_engine_url(conninfo: str) -> str:
    """Rewrite a psycopg DSN to the SQLAlchemy ``postgresql+psycopg`` dialect URL.

    The pool is constructed from a plain ``postgresql://…`` DSN (psycopg3); the
    Core engine needs the ``+psycopg`` driver suffix to pick psycopg3 (else
    SQLAlchemy defaults to psycopg2). Any other scheme/prefix (already-qualified
    URLs) is passed through unchanged."""
    if conninfo.startswith("postgresql+"):
        return conninfo
    if conninfo.startswith("postgresql://"):
        return "postgresql+psycopg://" + conninfo[len("postgresql://") :]
    if conninfo.startswith("postgres://"):
        return "postgresql+psycopg://" + conninfo[len("postgres://") :]
    return conninfo


def provision_schema_sync(conn: Any) -> None:  # noqa: ANN401 - raw psycopg sync conn
    """Create the FULL schema on a raw sync psycopg connection (idempotent).

    Used by the operator command ``ultrahelpdesk tenant add`` (cli._provision_tenant),
    which provisions tenants over a one-off sync connection and must ensure the
    tables exist first. Mirrors :meth:`PgStore.init_schema` without an async engine:
    the ``vector`` extension, then the Core metadata DDL (tables + reflectable
    indexes), then the RLS backstop (best-effort). Compiling the DDL from the same
    ``MetaData`` keeps the sync and async paths from drifting (ADR-0006)."""
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.engine.interfaces import Dialect
    from sqlalchemy.schema import CreateIndex, CreateTable

    dialect = cast("Dialect", postgresql.dialect())  # type: ignore[no-untyped-call]
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    for table in metadata.sorted_tables:
        conn.execute(str(CreateTable(table, if_not_exists=True).compile(dialect=dialect)))
        for index in table.indexes:
            conn.execute(str(CreateIndex(index, if_not_exists=True).compile(dialect=dialect)))
    try:
        conn.execute(RLS_DDL)
    except Exception as exc:  # noqa: BLE001 - RLS is a backstop, not load-bearing
        log.warning("store.pg: RLS DDL skipped", error=str(exc))


def _register_pgvector(engine: AsyncEngine) -> None:
    """Register the pgvector type adapters on every new DBAPI connection.

    Without this, ``vector`` round-trips break (the embedding binds/reads fail).
    psycopg3's ``register_vector_async`` is awaitable, so it is bridged via the
    sync DBAPI connection's ``run_async`` hook on the connect event."""

    @event.listens_for(engine.sync_engine, "connect")
    def _on_connect(dbapi_conn: Any, _record: Any) -> None:  # noqa: ANN401
        dbapi_conn.run_async(register_vector_async)


class PgStore:
    """SQLAlchemy Core async Store over an ``AsyncEngine`` (postgresql+psycopg).

    Construct via :meth:`create` (builds the engine from the pool's DSN and awaits
    init_schema once). Reads borrow a connection via ``engine.connect()``; writes
    via ``engine.begin()``. The original psycopg ``AsyncConnectionPool`` is kept on
    ``self.pool`` for callers that still own it (the FastAPI lifespan, the
    PgVectorRetriever), but all query construction goes through Core. Every method
    keeps its ``WHERE tenant_id`` filter and ``_owned`` re-check — isolation is a
    contract of the interface, not an after-thought.
    """

    def __init__(self, pool: Any, engine: AsyncEngine) -> None:
        self.pool = pool
        self.engine = engine

    @classmethod
    async def create(cls, pool: Any) -> "PgStore":
        url = _to_engine_url(pool.conninfo)
        # Bootstrap the `vector` extension on an engine WITHOUT the pgvector connect
        # hook: register_vector_async looks up the `vector` type on connect, which
        # does not exist yet on a fresh DB (chicken-and-egg). Create the extension
        # first on a throwaway engine, dispose it, then build the real engine whose
        # connections register the type and run the rest of the schema.
        bootstrap = create_async_engine(url)
        try:
            async with bootstrap.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        finally:
            await bootstrap.dispose()

        engine = create_async_engine(url, pool_pre_ping=True)
        _register_pgvector(engine)
        store = cls(pool, engine)
        await store.init_schema()
        return store

    async def init_schema(self) -> None:
        """Create the FULL schema on a fresh DB (idempotent).

        Core ``metadata.create_all`` builds the tables + reflectable indexes (incl.
        the ivfflat cosine index and the partial-unique ticket_external_idx); the
        ``vector`` extension is created by :meth:`create` before the engine's
        pgvector hook attaches, and the RLS backstop runs last. Alembic owns
        versioned migrations for real deployments; this keeps a bare testcontainer
        / dev boot self-sufficient.
        """
        async with self.engine.begin() as conn:
            # Extension is idempotent (already created in create()); re-assert so
            # init_schema is self-sufficient if ever called standalone.
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(metadata.create_all)
            # RLS backstop runs after the base DDL so the tables exist. Best-effort:
            # enabling RLS/policies requires table-owner privileges; if the app role
            # lacks them (managed PG) we log and continue — the app-layer WHERE
            # predicates remain the primary isolation, RLS is defense-in-depth.
            try:
                await conn.execute(text(RLS_DDL))
            except Exception as exc:  # noqa: BLE001 - RLS is a backstop, not load-bearing
                log.warning("store.pg: RLS DDL skipped", error=str(exc))

    # --- seeding -----------------------------------------------------------
    def add_tenant(self, tenant: Tenant) -> Tenant:
        """Part of the Store contract for parity with InMemoryStore.

        Postgres tenants are provisioned out-of-band by the operator command
        ``ultrahelpdesk tenant add`` (cli._provision_tenant), which owns secret
        generation/printing and runs the idempotent DDL+upsert over a sync
        connection. The async server path never seeds tenants into Postgres, so
        this method is intentionally not a runtime entry point."""
        raise NotImplementedError(
            "PgStore tenants are provisioned via `ultrahelpdesk tenant add` "
            "(cli._provision_tenant); add_tenant is in-memory-only seeding."
        )

    # --- tenant scoping (RLS) ----------------------------------------------
    @staticmethod
    async def _set_tenant(conn: AsyncConnection, tenant_id: str) -> None:
        """Bind the transaction-local `app.tenant_id` GUC the RLS policies read.

        `set_config(name, value, is_local=true)` confines the setting to the
        current transaction, so a pooled connection reused by another request
        never carries a stale tenant. Call inside an open transaction (the GUC is
        reset at COMMIT/ROLLBACK). Core ``connect()`` opens an implicit
        transaction, so ``is_local`` holds for the borrowed connection's lifetime."""
        await conn.execute(text("SELECT set_config('app.tenant_id', :t, true)"), {"t": tenant_id})

    @asynccontextmanager
    async def _scoped(self, tenant_id: str) -> AsyncIterator[AsyncConnection]:
        """Borrow a read connection with the tenant GUC set (reads, no commit)."""
        async with self.engine.connect() as conn:
            await self._set_tenant(conn, tenant_id)
            yield conn

    @asynccontextmanager
    async def _scoped_tx(self, tenant_id: str) -> AsyncIterator[AsyncConnection]:
        """Borrow a write transaction with the tenant GUC set (commits on exit)."""
        async with self.engine.begin() as conn:
            await self._set_tenant(conn, tenant_id)
            yield conn

    # --- isolation gate ----------------------------------------------------
    async def _owned(self, conn: AsyncConnection, tenant_id: str, ticket_id: str) -> Ticket | None:
        """Single ownership check: a row is visible only with matching tenant_id."""
        stmt = select(ticket).where(ticket.c.id == ticket_id, ticket.c.tenant_id == tenant_id)
        row = (await conn.execute(stmt)).mappings().one_or_none()
        return self._ticket(row) if row else None

    # --- row mappers -------------------------------------------------------
    @staticmethod
    def _tenant(row: Any) -> Tenant:  # noqa: ANN401 - RowMapping
        return Tenant(**row)

    @staticmethod
    def _ticket(row: Any) -> Ticket:  # noqa: ANN401 - RowMapping
        return Ticket(**row)

    @staticmethod
    def _message(row: Any) -> Message:  # noqa: ANN401 - RowMapping
        return Message(**row)

    @staticmethod
    def _report(row: Any) -> SupportReport:  # noqa: ANN401 - RowMapping
        return SupportReport(**row)

    # --- tenants -----------------------------------------------------------
    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        async with self.engine.connect() as conn:
            stmt = select(tenant).where(tenant.c.id == tenant_id)
            row = (await conn.execute(stmt)).mappings().one_or_none()
            return self._tenant(row) if row else None

    async def list_tenants(self) -> list[Tenant]:
        async with self.engine.connect() as conn:
            stmt = select(tenant).order_by(tenant.c.id)
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._tenant(r) for r in rows]

    # --- tickets -----------------------------------------------------------
    async def create_ticket(
        self, tenant: str, *, subject: str, opened_by: str, body: str
    ) -> tuple[Ticket, Message]:
        now = _now()
        tid, mid = _id(), _id()
        async with self._scoped_tx(tenant) as conn:
            await conn.execute(
                ticket.insert().values(
                    id=tid,
                    tenant_id=tenant,
                    subject=subject,
                    status=TicketStatus.open.value,
                    opened_by=opened_by,
                    created_at=now,
                    updated_at=now,
                )
            )
            await conn.execute(
                message.insert().values(
                    id=mid,
                    ticket_id=tid,
                    author_role=Role.user.value,
                    author_sub=opened_by,
                    body=body,
                    is_ai=False,
                    created_at=now,
                )
            )
        return (
            Ticket(
                id=tid,
                tenant_id=tenant,
                subject=subject,
                status=TicketStatus.open,
                opened_by=opened_by,
                created_at=now,
                updated_at=now,
            ),
            Message(
                id=mid,
                ticket_id=tid,
                author_role=Role.user,
                author_sub=opened_by,
                body=body,
                is_ai=False,
                created_at=now,
            ),
        )

    async def ticket_overview(self, limit: int = 10) -> dict[str, Any]:
        async with self.engine.connect() as conn:
            counts_stmt = select(ticket.c.status, func.count().label("n")).group_by(ticket.c.status)
            counts = {r["status"]: r["n"] for r in (await conn.execute(counts_stmt)).mappings()}
            recent_stmt = (
                select(
                    ticket.c.id,
                    ticket.c.tenant_id,
                    ticket.c.subject,
                    ticket.c.status,
                    ticket.c.opened_by,
                    ticket.c.intent,
                    ticket.c.urgency,
                    ticket.c.external_category,
                    ticket.c.draft,
                    ticket.c.classified,
                    ticket.c.updated_at,
                )
                .order_by(ticket.c.created_at.desc())
                .limit(limit)
            )
            recent = (await conn.execute(recent_stmt)).mappings().all()
        return {"counts": counts, "recent": [dict(r) for r in recent]}

    async def get_ticket(self, tenant: str, ticket_id: str) -> Ticket | None:
        async with self._scoped(tenant) as conn:
            return await self._owned(conn, tenant, ticket_id)

    async def list_tickets(
        self, tenant: str, *, status: TicketStatus | None = None
    ) -> list[Ticket]:
        stmt = select(ticket).where(ticket.c.tenant_id == tenant)
        if status is not None:
            stmt = stmt.where(ticket.c.status == status.value)
        stmt = stmt.order_by(ticket.c.created_at)
        async with self._scoped(tenant) as conn:
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._ticket(r) for r in rows]

    async def list_user_tickets(self, tenant: str, sub: str) -> list[Ticket]:
        stmt = (
            select(ticket)
            .where(ticket.c.tenant_id == tenant, ticket.c.opened_by == sub)
            .order_by(ticket.c.created_at)
        )
        async with self._scoped(tenant) as conn:
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._ticket(r) for r in rows]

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
        now = _now()
        mid = _id()
        async with self._scoped_tx(tenant) as conn:
            if await self._owned(conn, tenant, ticket_id) is None:
                return None
            await conn.execute(
                message.insert().values(
                    id=mid,
                    ticket_id=ticket_id,
                    author_role=author_role.value,
                    author_sub=author_sub,
                    body=body,
                    is_ai=is_ai,
                    created_at=now,
                )
            )
            await conn.execute(
                update(ticket)
                .where(ticket.c.id == ticket_id, ticket.c.tenant_id == tenant)
                .values(updated_at=now)
            )
        return Message(
            id=mid,
            ticket_id=ticket_id,
            author_role=author_role,
            author_sub=author_sub,
            body=body,
            is_ai=is_ai,
            created_at=now,
        )

    async def list_messages(self, tenant: str, ticket_id: str) -> list[Message]:
        async with self._scoped(tenant) as conn:
            if await self._owned(conn, tenant, ticket_id) is None:
                return []
            stmt = (
                select(message)
                .where(message.c.ticket_id == ticket_id)
                .order_by(message.c.created_at)
            )
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._message(r) for r in rows]

    # --- status ------------------------------------------------------------
    async def set_status(self, tenant: str, ticket_id: str, status: TicketStatus) -> Ticket | None:
        now = _now()
        async with self._scoped_tx(tenant) as conn:
            stmt = (
                update(ticket)
                .where(ticket.c.id == ticket_id, ticket.c.tenant_id == tenant)
                .values(status=status.value, updated_at=now)
                .returning(ticket)
            )
            row = (await conn.execute(stmt)).mappings().one_or_none()
            return self._ticket(row) if row else None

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
        now = _now()
        created = created_at or now
        updated = updated_at or now
        async with self._scoped_tx(tenant) as conn:
            # Idempotent upsert on the partial unique index. COALESCE keeps a
            # previously-computed draft/classified flag unless a new one is passed.
            ins = pg_insert(ticket).values(
                id=_id(),
                tenant_id=tenant,
                subject=subject or "(no subject)",
                status=status.value,
                opened_by=opened_by,
                created_at=created,
                updated_at=updated,
                source=source,
                external_id=external_id,
                external_status=external_status,
                external_category=external_category,
                rating=rating,
                draft=draft,
                classified=classified,
            )
            excl = ins.excluded
            stmt = ins.on_conflict_do_update(
                index_elements=[ticket.c.tenant_id, ticket.c.source, ticket.c.external_id],
                index_where=text("source IS NOT NULL AND external_id IS NOT NULL"),
                set_={
                    "subject": excl.subject,
                    "status": excl.status,
                    # opened_by: a real opener identity (e.g. an email, sent by a
                    # later/backfill event) overwrites the generic "external"
                    # placeholder, but a generic value never clobbers a captured
                    # identity.
                    "opened_by": func.coalesce(
                        func.nullif(excl.opened_by, "external"), ticket.c.opened_by
                    ),
                    "external_status": excl.external_status,
                    "external_category": excl.external_category,
                    # CSAT is sticky: a later message/updated event whose snapshot
                    # has no rating yet must not wipe a previously-captured one,
                    # else avg_csat reads null though a rating was sent. COALESCE
                    # keeps the old rating unless the new event carries a non-null.
                    "rating": func.coalesce(excl.rating, ticket.c.rating),
                    "updated_at": excl.updated_at,
                    "draft": func.coalesce(excl.draft, ticket.c.draft),
                    "classified": ticket.c.classified.op("OR")(excl.classified),
                },
            ).returning(ticket)
            row = (await conn.execute(stmt)).mappings().one()
            stored = self._ticket(row)
            if messages is not None:
                await conn.execute(message.delete().where(message.c.ticket_id == stored.id))
                for m in messages:
                    role = msg_field(m, "author_role", Role.user)
                    await conn.execute(
                        message.insert().values(
                            id=_id(),
                            ticket_id=stored.id,
                            author_role=role.value if isinstance(role, Role) else role,
                            author_sub=msg_field(m, "author_sub", "external"),
                            body=msg_field(m, "body"),
                            is_ai=msg_field(m, "is_ai", False),
                            created_at=msg_field(m, "created_at") or now,
                        )
                    )
        return stored

    async def list_tickets_for_analysis(
        self, tenant: str, *, only_unclassified: bool = False
    ) -> list[Ticket]:
        stmt = select(ticket).where(ticket.c.tenant_id == tenant)
        if only_unclassified:
            stmt = stmt.where(ticket.c.classified == False)  # noqa: E712 - SQL boolean literal
        stmt = stmt.order_by(ticket.c.created_at)
        async with self._scoped(tenant) as conn:
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._ticket(r) for r in rows]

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
        now = _now()
        async with self._scoped_tx(tenant) as conn:
            stmt = (
                update(ticket)
                .where(ticket.c.id == ticket_id, ticket.c.tenant_id == tenant)
                .values(
                    intent=intent,
                    urgency=urgency,
                    external_category=category,
                    draft=draft,
                    classified=True,
                    updated_at=now,
                )
                .returning(ticket)
            )
            row = (await conn.execute(stmt)).mappings().one_or_none()
            return self._ticket(row) if row else None

    async def ticket_stats(self, tenant: str | None = None) -> dict[str, Any]:
        def _scope(stmt: Any) -> Any:  # noqa: ANN401
            return stmt.where(ticket.c.tenant_id == tenant) if tenant is not None else stmt

        async with self.engine.connect() as conn:
            if tenant is not None:
                await self._set_tenant(conn, tenant)
            by_status_stmt = _scope(select(ticket.c.status, func.count().label("n"))).group_by(
                ticket.c.status
            )
            by_status = {
                r["status"]: r["n"] for r in (await conn.execute(by_status_stmt)).mappings()
            }

            cat = func.coalesce(ticket.c.external_category, "unclassified").label("c")
            by_cat_stmt = _scope(select(cat, func.count().label("n"))).group_by(cat)
            by_category = {
                (r["c"] or "unclassified"): r["n"]
                for r in (await conn.execute(by_cat_stmt)).mappings()
            }

            urg = func.coalesce(ticket.c.urgency, "unknown").label("u")
            by_urg_stmt = _scope(select(urg, func.count().label("n"))).group_by(urg)
            by_urgency = {
                (r["u"] or "unknown"): r["n"] for r in (await conn.execute(by_urg_stmt)).mappings()
            }

            ratings_stmt = _scope(select(ticket.c.rating)).where(ticket.c.rating.isnot(None))
            ratings = [r["rating"] for r in (await conn.execute(ratings_stmt)).mappings()]

            # Exact per-row ok/not-ok (each ticket counted at most once; the two
            # sets are disjoint, so no double-count even when a row is both
            # unresolved and low-rated).
            ok_col = (
                func.count()
                .filter(
                    ticket.c.status.in_(["resolved", "closed"]),
                    (ticket.c.rating >= 4) | (ticket.c.rating.is_(None)),
                )
                .label("ok")
            )
            not_ok_col = (
                func.count()
                .filter(ticket.c.status.in_(["open", "pending_human"]) | (ticket.c.rating <= 2))
                .label("not_ok")
            )
            oknok = (await conn.execute(_scope(select(ok_col, not_ok_col)))).mappings().one()
            total = sum(by_status.values())
        return {
            "total": total,
            "by_status": by_status,
            "by_category": by_category,
            "by_urgency": by_urgency,
            "ratings": ratings,
            "ok": int(oknok["ok"] or 0),
            "not_ok": int(oknok["not_ok"] or 0),
        }

    async def save_report(self, report: SupportReport) -> SupportReport:
        async with self._scoped_tx(report.tenant_id) as conn:
            await conn.execute(
                support_report.insert().values(
                    id=report.id,
                    tenant_id=report.tenant_id,
                    scope=report.scope,
                    period_start=report.period_start,
                    period_end=report.period_end,
                    markdown=report.markdown,
                    stats=report.stats,
                    created_at=report.created_at,
                )
            )
        return report

    async def get_latest_report(self, tenant: str, scope: str = "tenant") -> SupportReport | None:
        async with self._scoped(tenant) as conn:
            stmt = (
                select(support_report)
                .where(
                    support_report.c.tenant_id == tenant,
                    support_report.c.scope == scope,
                )
                .order_by(support_report.c.created_at.desc())
                .limit(1)
            )
            row = (await conn.execute(stmt)).mappings().one_or_none()
            return self._report(row) if row else None

    async def list_reports(self, tenant: str, *, limit: int = 20) -> list[SupportReport]:
        async with self._scoped(tenant) as conn:
            stmt = (
                select(support_report)
                .where(support_report.c.tenant_id == tenant)
                .order_by(support_report.c.created_at.desc())
                .limit(limit)
            )
            rows = (await conn.execute(stmt)).mappings().all()
            return [self._report(r) for r in rows]

    # --- RAG knowledge base ------------------------------------------------
    async def upsert_kb_chunks(
        self,
        tenant: str,
        kb_namespace: str,
        rows: list[KbChunkRow | tuple[str, str, str, list[float]]],
    ) -> int:
        """Idempotently upsert embedded KB chunks for one tenant namespace.

        Each row is a KbChunkRow (or legacy (doc_id, chunk_id, text, embedding)
        tuple — KbChunkRow is a NamedTuple so unpacking is identical). The
        ON CONFLICT on the (tenant_id, kb_namespace, doc_id, chunk_id) unique
        index makes re-ingest overwrite text+embedding rather than duplicate. The
        embedding is bound as a native pgvector VECTOR param (list[float]), never
        string-interpolated. Returns the number of rows upserted."""
        if not rows:
            return 0
        n = 0
        async with self._scoped_tx(tenant) as conn:
            for doc_id, chunk_id, chunk_text, embedding in rows:
                ins = pg_insert(kb_chunk).values(
                    id=_id(),
                    tenant_id=tenant,
                    kb_namespace=kb_namespace,
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    text=chunk_text,
                    embedding=list(embedding),
                )
                stmt = ins.on_conflict_do_update(
                    index_elements=[
                        kb_chunk.c.tenant_id,
                        kb_chunk.c.kb_namespace,
                        kb_chunk.c.doc_id,
                        kb_chunk.c.chunk_id,
                    ],
                    set_={
                        "text": ins.excluded.text,
                        "embedding": ins.excluded.embedding,
                        "created_at": func.now(),
                    },
                )
                await conn.execute(stmt)
                n += 1
        return n

    async def kb_stats(self, tenant: str | None = None) -> dict[str, int]:
        """Chunk count per kb_namespace (optionally scoped to one tenant)."""
        stmt = select(kb_chunk.c.kb_namespace, func.count().label("n"))
        if tenant is not None:
            stmt = stmt.where(kb_chunk.c.tenant_id == tenant)
        stmt = stmt.group_by(kb_chunk.c.kb_namespace).order_by(kb_chunk.c.kb_namespace)
        async with self.engine.connect() as conn:
            if tenant is not None:
                await self._set_tenant(conn, tenant)
            rows = (await conn.execute(stmt)).mappings().all()
        return {r["kb_namespace"]: int(r["n"]) for r in rows}

    async def kb_chunk_count(self) -> int:
        """Total KB chunk count across the whole DB (cheap, for /metrics.json)."""
        async with self.engine.connect() as conn:
            row = (await conn.execute(select(func.count()).select_from(kb_chunk))).scalar()
        return int(row) if row is not None else 0
