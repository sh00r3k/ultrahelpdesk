"""Postgres-backed Store via psycopg3 — the production persistence path.

Mirrors InMemoryStore's API and isolation contract: every query carries
`WHERE tenant_id = %s`, and ownership is re-checked through `_owned` exactly as
in the in-memory version, so a connection scoped to one tenant cannot touch
another's rows. Not exercised by the unit suite (guarded by DB reachability);
the in-memory store is the test substrate.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, cast
from uuid import uuid4

from agentkit import get_logger
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from ..schemas import Message, Role, SupportReport, Tenant, Ticket, TicketStatus
from .base import KbChunkRow, StoredMessage, msg_field

log = get_logger("ultrahelpdesk.store.pg")

# Row shape after ``row_factory = dict_row``: a plain mapping keyed by column name.
# Acquiring connections via ``_dict_conn`` types them as ``AsyncConnection[DictRow]``
# so fetched rows index by column name without a per-call ``# type: ignore``
# (ARCH-007 — clears the blanket tuple-index errors).
DictRow = dict[str, Any]

# DDL is idempotent (CREATE TABLE / ADD COLUMN / CREATE INDEX … IF NOT EXISTS) so
# init_schema() can run on every boot without clobbering the original
# tenant/ticket/message tables. The support-intelligence columns are all nullable
# additions; the UNIQUE index over (tenant_id, source, external_id) is what makes
# the webhook upsert idempotent.
DDL = """
CREATE TABLE IF NOT EXISTS tenant (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    hmac_secret  TEXT NOT NULL,
    ai_mode      TEXT NOT NULL DEFAULT 'off',
    kb_namespace TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS ticket (
    id         TEXT PRIMARY KEY,
    tenant_id  TEXT NOT NULL REFERENCES tenant(id),
    subject    TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'open',
    opened_by  TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS ticket_tenant_idx ON ticket(tenant_id);
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS source            TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS external_id       TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS external_status   TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS external_category TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS rating            INTEGER;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS intent            TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS urgency           TEXT;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS classified        BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE ticket ADD COLUMN IF NOT EXISTS draft             TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS ticket_external_idx
    ON ticket(tenant_id, source, external_id)
    WHERE source IS NOT NULL AND external_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS message (
    id          TEXT PRIMARY KEY,
    ticket_id   TEXT NOT NULL REFERENCES ticket(id),
    author_role TEXT NOT NULL,
    author_sub  TEXT NOT NULL,
    body        TEXT NOT NULL,
    is_ai       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS message_ticket_idx ON message(ticket_id);
CREATE TABLE IF NOT EXISTS support_report (
    id           TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    scope        TEXT NOT NULL DEFAULT 'tenant',
    period_start TIMESTAMPTZ NOT NULL,
    period_end   TIMESTAMPTZ NOT NULL,
    markdown     TEXT NOT NULL,
    stats        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS support_report_tenant_idx ON support_report(tenant_id, scope, created_at DESC);
-- RAG knowledge base (Plan 5 §1.1/§1.2). pgvector is enabled in the helpdesk DB;
-- the extension create is idempotent and a no-op when already present. Each chunk
-- is addressed by (tenant_id, kb_namespace, doc_id, chunk_id) — the UNIQUE index
-- makes the ingest upsert idempotent (re-ingesting a doc overwrites its chunks).
-- The embedding column is vector(768) for nomic-embed-text; an ivfflat index on
-- cosine distance accelerates top-k search, plus a btree on the namespace scope.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS kb_chunk (
    id           TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    kb_namespace TEXT NOT NULL,
    doc_id       TEXT NOT NULL,
    chunk_id     TEXT NOT NULL,
    text         TEXT NOT NULL,
    embedding    vector(768),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS kb_chunk_key_idx
    ON kb_chunk(tenant_id, kb_namespace, doc_id, chunk_id);
CREATE INDEX IF NOT EXISTS kb_chunk_ns_idx ON kb_chunk(tenant_id, kb_namespace);
CREATE INDEX IF NOT EXISTS kb_chunk_embedding_idx
    ON kb_chunk USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""

# Row-level security backstop (SEC-02): defense-in-depth under the app-layer
# WHERE tenant_id = %s predicates. Every tenant-scoped table enables RLS and gets
# a single tenant_isolation policy keyed on the transaction-local GUC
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


class PgStore:
    """psycopg3 async Store over a shared AsyncConnectionPool.

    Construct via :meth:`create` (awaits init_schema once). Each method borrows a
    connection from the pool, sets dict_row, and awaits its queries — so the event
    loop is never blocked. Mirrors the monitoring agent's IncidentStore shape.
    """

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    @classmethod
    async def create(cls, pool: AsyncConnectionPool) -> "PgStore":
        store = cls(pool)
        await store.init_schema()
        return store

    async def init_schema(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(DDL)
            # RLS backstop runs after the base DDL so the tables exist. Best-effort:
            # enabling RLS/policies requires table-owner privileges; if the app role
            # lacks them (managed PG) we log and continue — the app-layer WHERE
            # predicates remain the primary isolation, RLS is defense-in-depth.
            try:
                await conn.execute(RLS_DDL)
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

    # --- connection helper -------------------------------------------------
    @asynccontextmanager
    async def _dict_conn(self) -> AsyncIterator[AsyncConnection[DictRow]]:
        """Borrow a pooled connection with dict_row rows (column-keyed mappings).

        Centralises the ``row_factory = dict_row`` set + the cast that lets mypy
        see fetched rows as ``DictRow`` mappings rather than positional tuples."""
        async with self.pool.connection() as conn:
            # psycopg's row_factory setter is typed as AsyncRowFactory[tuple]; the
            # dict_row maker is a well-known false positive against that signature.
            conn.row_factory = dict_row  # type: ignore[assignment]
            yield cast("AsyncConnection[DictRow]", conn)

    # --- tenant scoping (RLS) ----------------------------------------------
    @staticmethod
    async def _set_tenant(conn: AsyncConnection[Any], tenant: str) -> None:
        """Bind the transaction-local `app.tenant_id` GUC the RLS policies read.

        `set_config(name, value, is_local=true)` confines the setting to the
        current transaction, so a pooled connection reused by another request
        never carries a stale tenant. Call inside an open transaction (the GUC is
        reset at COMMIT/ROLLBACK)."""
        await conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))

    # --- isolation gate ----------------------------------------------------
    async def _owned(
        self, conn: AsyncConnection[DictRow], tenant: str, ticket_id: str
    ) -> Ticket | None:
        """Single ownership check: a row is visible only with matching tenant_id."""
        cur = await conn.execute(
            "SELECT * FROM ticket WHERE id = %s AND tenant_id = %s",
            (ticket_id, tenant),
        )
        row = await cur.fetchone()
        return self._ticket(row) if row else None

    # --- row mappers -------------------------------------------------------
    @staticmethod
    def _tenant(row: DictRow) -> Tenant:
        return Tenant(**row)

    @staticmethod
    def _ticket(row: DictRow) -> Ticket:
        return Ticket(**row)

    @staticmethod
    def _message(row: DictRow) -> Message:
        return Message(**row)

    # --- tenants -----------------------------------------------------------
    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        async with self._dict_conn() as conn:
            cur = await conn.execute("SELECT * FROM tenant WHERE id = %s", (tenant_id,))
            row = await cur.fetchone()
            return self._tenant(row) if row else None

    async def list_tenants(self) -> list[Tenant]:
        async with self._dict_conn() as conn:
            cur = await conn.execute("SELECT * FROM tenant ORDER BY id")
            rows = await cur.fetchall()
            return [self._tenant(r) for r in rows]

    # --- tickets -----------------------------------------------------------
    async def create_ticket(
        self, tenant: str, *, subject: str, opened_by: str, body: str
    ) -> tuple[Ticket, Message]:
        now = _now()
        tid, mid = _id(), _id()
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await self._set_tenant(conn, tenant)
                await conn.execute(
                    "INSERT INTO ticket (id, tenant_id, subject, status, opened_by, created_at, updated_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (tid, tenant, subject, TicketStatus.open.value, opened_by, now, now),
                )
                await conn.execute(
                    "INSERT INTO message (id, ticket_id, author_role, author_sub, body, is_ai, created_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (mid, tid, Role.user.value, opened_by, body, False, now),
                )
        ticket = Ticket(
            id=tid,
            tenant_id=tenant,
            subject=subject,
            status=TicketStatus.open,
            opened_by=opened_by,
            created_at=now,
            updated_at=now,
        )
        msg = Message(
            id=mid,
            ticket_id=tid,
            author_role=Role.user,
            author_sub=opened_by,
            body=body,
            is_ai=False,
            created_at=now,
        )
        return ticket, msg

    async def ticket_overview(self, limit: int = 10) -> dict[str, Any]:
        async with self._dict_conn() as conn:
            cur = await conn.execute("SELECT status, count(*) AS n FROM ticket GROUP BY status")
            counts = {r["status"]: r["n"] for r in await cur.fetchall()}
            cur = await conn.execute(
                "SELECT id, tenant_id, subject, status, opened_by, intent, urgency,"
                "       external_category, draft, classified, updated_at FROM ticket"
                " ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            recent = await cur.fetchall()
        return {"counts": counts, "recent": [dict(r) for r in recent]}

    async def get_ticket(self, tenant: str, ticket_id: str) -> Ticket | None:
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            return await self._owned(conn, tenant, ticket_id)

    async def list_tickets(
        self, tenant: str, *, status: TicketStatus | None = None
    ) -> list[Ticket]:
        sql = "SELECT * FROM ticket WHERE tenant_id = %s"
        params: list[object] = [tenant]
        if status is not None:
            sql += " AND status = %s"
            params.append(status.value)
        sql += " ORDER BY created_at"
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
            return [self._ticket(r) for r in rows]

    async def list_user_tickets(self, tenant: str, sub: str) -> list[Ticket]:
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(
                "SELECT * FROM ticket WHERE tenant_id = %s AND opened_by = %s ORDER BY created_at",
                (tenant, sub),
            )
            rows = await cur.fetchall()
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
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            if await self._owned(conn, tenant, ticket_id) is None:
                return None
            async with conn.transaction():
                await self._set_tenant(conn, tenant)
                await conn.execute(
                    "INSERT INTO message (id, ticket_id, author_role, author_sub, body, is_ai, created_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (mid, ticket_id, author_role.value, author_sub, body, is_ai, now),
                )
                await conn.execute(
                    "UPDATE ticket SET updated_at = %s WHERE id = %s AND tenant_id = %s",
                    (now, ticket_id, tenant),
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
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            if await self._owned(conn, tenant, ticket_id) is None:
                return []
            cur = await conn.execute(
                "SELECT * FROM message WHERE ticket_id = %s ORDER BY created_at",
                (ticket_id,),
            )
            rows = await cur.fetchall()
            return [self._message(r) for r in rows]

    # --- status ------------------------------------------------------------
    async def set_status(self, tenant: str, ticket_id: str, status: TicketStatus) -> Ticket | None:
        now = _now()
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(
                "UPDATE ticket SET status = %s, updated_at = %s"
                " WHERE id = %s AND tenant_id = %s RETURNING *",
                (status.value, now, ticket_id, tenant),
            )
            row = await cur.fetchone()
            return self._ticket(row) if row else None

    # --- support-intelligence ----------------------------------------------
    @staticmethod
    def _report(row: DictRow) -> SupportReport:
        return SupportReport(**row)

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
        async with self._dict_conn() as conn:
            async with conn.transaction():
                await self._set_tenant(conn, tenant)
                # Idempotent upsert on the partial unique index. COALESCE keeps a
                # previously-computed draft/classified flag unless a new one is passed.
                cur = await conn.execute(
                    """
                    INSERT INTO ticket
                        (id, tenant_id, subject, status, opened_by, created_at, updated_at,
                         source, external_id, external_status, external_category, rating,
                         draft, classified)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (tenant_id, source, external_id)
                    WHERE source IS NOT NULL AND external_id IS NOT NULL
                    DO UPDATE SET
                        subject           = EXCLUDED.subject,
                        status            = EXCLUDED.status,
                        -- opened_by: a real opener identity (e.g. an email, sent by
                        -- a later/backfill event) overwrites the generic "external"
                        -- placeholder, but a generic value never clobbers a captured
                        -- identity.
                        opened_by         = CASE
                            WHEN EXCLUDED.opened_by IS NOT NULL
                                 AND EXCLUDED.opened_by <> 'external'
                            THEN EXCLUDED.opened_by ELSE ticket.opened_by END,
                        external_status   = EXCLUDED.external_status,
                        external_category = EXCLUDED.external_category,
                        -- CSAT is sticky: a later message/updated event whose snapshot
                        -- has no rating yet must not wipe a previously-captured one,
                        -- else avg_csat reads null though a rating was sent. COALESCE
                        -- keeps the old rating unless the new event carries a non-null.
                        rating            = COALESCE(EXCLUDED.rating, ticket.rating),
                        updated_at        = EXCLUDED.updated_at,
                        draft             = COALESCE(EXCLUDED.draft, ticket.draft),
                        classified        = ticket.classified OR EXCLUDED.classified
                    RETURNING *
                    """,
                    (
                        _id(),
                        tenant,
                        subject or "(no subject)",
                        status.value,
                        opened_by,
                        created,
                        updated,
                        source,
                        external_id,
                        external_status,
                        external_category,
                        rating,
                        draft,
                        classified,
                    ),
                )
                row = await cur.fetchone()
                assert row is not None  # INSERT ... RETURNING * always yields a row
                ticket = self._ticket(row)
                if messages is not None:
                    await conn.execute("DELETE FROM message WHERE ticket_id = %s", (ticket.id,))
                    for m in messages:
                        role = msg_field(m, "author_role", Role.user)
                        await conn.execute(
                            "INSERT INTO message (id, ticket_id, author_role, author_sub, body, is_ai, created_at)"
                            " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                            (
                                _id(),
                                ticket.id,
                                role.value if isinstance(role, Role) else role,
                                msg_field(m, "author_sub", "external"),
                                msg_field(m, "body"),
                                msg_field(m, "is_ai", False),
                                msg_field(m, "created_at") or now,
                            ),
                        )
        return ticket

    async def list_tickets_for_analysis(
        self, tenant: str, *, only_unclassified: bool = False
    ) -> list[Ticket]:
        sql = "SELECT * FROM ticket WHERE tenant_id = %s"
        if only_unclassified:
            sql += " AND classified = FALSE"
        sql += " ORDER BY created_at"
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(sql, (tenant,))
            rows = await cur.fetchall()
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
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(
                "UPDATE ticket SET intent = %s, urgency = %s, external_category = %s,"
                " draft = %s, classified = TRUE, updated_at = %s"
                " WHERE id = %s AND tenant_id = %s RETURNING *",
                (intent, urgency, category, draft, now, ticket_id, tenant),
            )
            row = await cur.fetchone()
            return self._ticket(row) if row else None

    async def ticket_stats(self, tenant: str | None = None) -> dict[str, Any]:
        where = "WHERE tenant_id = %s" if tenant is not None else ""
        params: tuple[str, ...] = (tenant,) if tenant is not None else ()
        async with self._dict_conn() as conn:
            cur = await conn.execute(
                f"SELECT status, count(*) AS n FROM ticket {where} GROUP BY status", params
            )
            by_status = {r["status"]: r["n"] for r in await cur.fetchall()}
            cur = await conn.execute(
                f"SELECT COALESCE(external_category,'unclassified') AS c, count(*) AS n"
                f" FROM ticket {where} GROUP BY c",
                params,
            )
            by_category = {(r["c"] or "unclassified"): r["n"] for r in await cur.fetchall()}
            cur = await conn.execute(
                f"SELECT COALESCE(urgency,'unknown') AS u, count(*) AS n"
                f" FROM ticket {where} GROUP BY u",
                params,
            )
            by_urgency = {(r["u"] or "unknown"): r["n"] for r in await cur.fetchall()}
            rating_where = (
                f"{where} AND rating IS NOT NULL" if where else "WHERE rating IS NOT NULL"
            )
            cur = await conn.execute(f"SELECT rating FROM ticket {rating_where}", params)
            ratings = [r["rating"] for r in await cur.fetchall()]
            # Exact per-row ok/not-ok (each ticket counted at most once; the two
            # sets are disjoint, so no double-count even when a row is both
            # unresolved and low-rated).
            cur = await conn.execute(
                f"SELECT"
                f" count(*) FILTER (WHERE status IN ('resolved','closed')"
                f"   AND (rating >= 4 OR rating IS NULL)) AS ok,"
                f" count(*) FILTER (WHERE status IN ('open','pending_human')"
                f"   OR rating <= 2) AS not_ok"
                f" FROM ticket {where}",
                params,
            )
            oknok = await cur.fetchone()
            assert oknok is not None  # count(*) aggregate always returns one row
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
        async with self.pool.connection() as conn:
            await self._set_tenant(conn, report.tenant_id)
            await conn.execute(
                "INSERT INTO support_report"
                " (id, tenant_id, scope, period_start, period_end, markdown, stats, created_at)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    report.id,
                    report.tenant_id,
                    report.scope,
                    report.period_start,
                    report.period_end,
                    report.markdown,
                    Jsonb(report.stats),
                    report.created_at,
                ),
            )
        return report

    async def get_latest_report(self, tenant: str, scope: str = "tenant") -> SupportReport | None:
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(
                "SELECT * FROM support_report WHERE tenant_id = %s AND scope = %s"
                " ORDER BY created_at DESC LIMIT 1",
                (tenant, scope),
            )
            row = await cur.fetchone()
            return self._report(row) if row else None

    async def list_reports(self, tenant: str, *, limit: int = 20) -> list[SupportReport]:
        async with self._dict_conn() as conn:
            await self._set_tenant(conn, tenant)
            cur = await conn.execute(
                "SELECT * FROM support_report WHERE tenant_id = %s ORDER BY created_at DESC LIMIT %s",
                (tenant, limit),
            )
            rows = await cur.fetchall()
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
        index makes re-ingest overwrite text+embedding rather than duplicate.
        Parameterized SQL only; the embedding is bound as a ::vector param, never
        interpolated. Returns the number of rows upserted."""
        if not rows:
            return 0
        n = 0
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await self._set_tenant(conn, tenant)
                for doc_id, chunk_id, text, embedding in rows:
                    await conn.execute(
                        "INSERT INTO kb_chunk"
                        " (id, tenant_id, kb_namespace, doc_id, chunk_id, text, embedding)"
                        " VALUES (%s, %s, %s, %s, %s, %s, %s::vector)"
                        " ON CONFLICT (tenant_id, kb_namespace, doc_id, chunk_id)"
                        " DO UPDATE SET text = EXCLUDED.text,"
                        "   embedding = EXCLUDED.embedding,"
                        "   created_at = now()",
                        (
                            _id(),
                            tenant,
                            kb_namespace,
                            doc_id,
                            chunk_id,
                            text,
                            _vector_literal(embedding),
                        ),
                    )
                    n += 1
        return n

    async def kb_stats(self, tenant: str | None = None) -> dict[str, int]:
        """Chunk count per kb_namespace (optionally scoped to one tenant)."""
        where = "WHERE tenant_id = %s" if tenant is not None else ""
        params: tuple[str, ...] = (tenant,) if tenant is not None else ()
        async with self._dict_conn() as conn:
            cur = await conn.execute(
                f"SELECT kb_namespace, count(*) AS n FROM kb_chunk {where}"
                f" GROUP BY kb_namespace ORDER BY kb_namespace",
                params,
            )
            rows = await cur.fetchall()
        return {r["kb_namespace"]: int(r["n"]) for r in rows}

    async def kb_chunk_count(self) -> int:
        """Total KB chunk count across the whole DB (cheap, for /metrics.json)."""
        async with self._dict_conn() as conn:
            cur = await conn.execute("SELECT count(*) AS n FROM kb_chunk")
            row = await cur.fetchone()
        return int(row["n"]) if row else 0


def _vector_literal(vec: list[float]) -> str:
    """pgvector text literal '[a,b,c]' for a bound ::vector parameter."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"
