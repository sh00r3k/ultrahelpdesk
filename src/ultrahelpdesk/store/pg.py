"""Postgres-backed Store via psycopg3 — the production persistence path.

Mirrors InMemoryStore's API and isolation contract: every query carries
`WHERE tenant_id = %s`, and ownership is re-checked through `_owned` exactly as
in the in-memory version, so a connection scoped to one tenant cannot touch
another's rows. Not exercised by the unit suite (guarded by DB reachability);
the in-memory store is the test substrate.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..schemas import Message, Role, SupportReport, Tenant, Ticket, TicketStatus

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


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _id() -> str:
    return uuid4().hex


class PgStore:
    """psycopg3 Store. Pass a DSN; `init_schema` creates the 3 tables."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _conn(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, row_factory=dict_row, autocommit=True)

    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(DDL)

    # --- isolation gate ----------------------------------------------------
    def _owned(self, conn: psycopg.Connection, tenant: str, ticket_id: str) -> Ticket | None:
        """Single ownership check: a row is visible only with matching tenant_id."""
        row = conn.execute(
            "SELECT * FROM ticket WHERE id = %s AND tenant_id = %s",
            (ticket_id, tenant),
        ).fetchone()
        return self._ticket(row) if row else None

    # --- row mappers -------------------------------------------------------
    @staticmethod
    def _tenant(row: dict) -> Tenant:
        return Tenant(**row)

    @staticmethod
    def _ticket(row: dict) -> Ticket:
        return Ticket(**row)

    @staticmethod
    def _message(row: dict) -> Message:
        return Message(**row)

    # --- tenants -----------------------------------------------------------
    def get_tenant(self, tenant_id: str) -> Tenant | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM tenant WHERE id = %s", (tenant_id,)).fetchone()
            return self._tenant(row) if row else None

    def list_tenants(self) -> list[Tenant]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM tenant ORDER BY id").fetchall()
            return [self._tenant(r) for r in rows]

    # --- tickets -----------------------------------------------------------
    def create_ticket(
        self, tenant: str, *, subject: str, opened_by: str, body: str
    ) -> tuple[Ticket, Message]:
        now = _now()
        tid, mid = _id(), _id()
        with self._conn() as conn:
            with conn.transaction():
                conn.execute(
                    "INSERT INTO ticket (id, tenant_id, subject, status, opened_by, created_at, updated_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (tid, tenant, subject, TicketStatus.open.value, opened_by, now, now),
                )
                conn.execute(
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

    def ticket_overview(self, limit: int = 10) -> dict:
        with self._conn() as conn:
            counts = {
                r["status"]: r["n"]
                for r in conn.execute(
                    "SELECT status, count(*) AS n FROM ticket GROUP BY status"
                ).fetchall()
            }
            recent = conn.execute(
                "SELECT id, tenant_id, subject, status, opened_by, intent, urgency,"
                "       external_category, draft, classified, updated_at FROM ticket"
                " ORDER BY created_at DESC LIMIT %s",
                (limit,),
            ).fetchall()
        return {"counts": counts, "recent": [dict(r) for r in recent]}

    def get_ticket(self, tenant: str, ticket_id: str) -> Ticket | None:
        with self._conn() as conn:
            return self._owned(conn, tenant, ticket_id)

    def list_tickets(self, tenant: str, *, status: TicketStatus | None = None) -> list[Ticket]:
        sql = "SELECT * FROM ticket WHERE tenant_id = %s"
        params: list[object] = [tenant]
        if status is not None:
            sql += " AND status = %s"
            params.append(status.value)
        sql += " ORDER BY created_at"
        with self._conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._ticket(r) for r in rows]

    def list_user_tickets(self, tenant: str, sub: str) -> list[Ticket]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM ticket WHERE tenant_id = %s AND opened_by = %s ORDER BY created_at",
                (tenant, sub),
            ).fetchall()
            return [self._ticket(r) for r in rows]

    # --- messages ----------------------------------------------------------
    def add_message(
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
        with self._conn() as conn:
            if self._owned(conn, tenant, ticket_id) is None:
                return None
            with conn.transaction():
                conn.execute(
                    "INSERT INTO message (id, ticket_id, author_role, author_sub, body, is_ai, created_at)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (mid, ticket_id, author_role.value, author_sub, body, is_ai, now),
                )
                conn.execute(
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

    def list_messages(self, tenant: str, ticket_id: str) -> list[Message]:
        with self._conn() as conn:
            if self._owned(conn, tenant, ticket_id) is None:
                return []
            rows = conn.execute(
                "SELECT * FROM message WHERE ticket_id = %s ORDER BY created_at",
                (ticket_id,),
            ).fetchall()
            return [self._message(r) for r in rows]

    # --- status ------------------------------------------------------------
    def set_status(self, tenant: str, ticket_id: str, status: TicketStatus) -> Ticket | None:
        now = _now()
        with self._conn() as conn:
            row = conn.execute(
                "UPDATE ticket SET status = %s, updated_at = %s"
                " WHERE id = %s AND tenant_id = %s RETURNING *",
                (status.value, now, ticket_id, tenant),
            ).fetchone()
            return self._ticket(row) if row else None

    # --- support-intelligence ----------------------------------------------
    @staticmethod
    def _report(row: dict) -> SupportReport:
        return SupportReport(**row)

    def upsert_external_ticket(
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
        messages: list[dict] | None = None,
        draft: str | None = None,
        classified: bool = False,
        first_user_message: str | None = None,
    ) -> Ticket:
        now = _now()
        created = created_at or now
        updated = updated_at or now
        with self._conn() as conn:
            with conn.transaction():
                # Idempotent upsert on the partial unique index. COALESCE keeps a
                # previously-computed draft/classified flag unless a new one is passed.
                row = conn.execute(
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
                ).fetchone()
                ticket = self._ticket(row)
                if messages is not None:
                    conn.execute("DELETE FROM message WHERE ticket_id = %s", (ticket.id,))
                    for m in messages:
                        role = m.get("author_role", Role.user)
                        conn.execute(
                            "INSERT INTO message (id, ticket_id, author_role, author_sub, body, is_ai, created_at)"
                            " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                            (
                                _id(),
                                ticket.id,
                                role.value if isinstance(role, Role) else role,
                                m.get("author_sub", "external"),
                                m["body"],
                                m.get("is_ai", False),
                                m.get("created_at") or now,
                            ),
                        )
        return ticket

    def list_tickets_for_analysis(
        self, tenant: str, *, only_unclassified: bool = False
    ) -> list[Ticket]:
        sql = "SELECT * FROM ticket WHERE tenant_id = %s"
        if only_unclassified:
            sql += " AND classified = FALSE"
        sql += " ORDER BY created_at"
        with self._conn() as conn:
            rows = conn.execute(sql, (tenant,)).fetchall()
            return [self._ticket(r) for r in rows]

    def set_intent_and_draft(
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
        with self._conn() as conn:
            row = conn.execute(
                "UPDATE ticket SET intent = %s, urgency = %s, external_category = %s,"
                " draft = %s, classified = TRUE, updated_at = %s"
                " WHERE id = %s AND tenant_id = %s RETURNING *",
                (intent, urgency, category, draft, now, ticket_id, tenant),
            ).fetchone()
            return self._ticket(row) if row else None

    def ticket_stats(self, tenant: str | None = None) -> dict:
        where = "WHERE tenant_id = %s" if tenant is not None else ""
        params: tuple = (tenant,) if tenant is not None else ()
        with self._conn() as conn:
            by_status = {
                r["status"]: r["n"]
                for r in conn.execute(
                    f"SELECT status, count(*) AS n FROM ticket {where} GROUP BY status", params
                ).fetchall()
            }
            by_category = {
                (r["c"] or "unclassified"): r["n"]
                for r in conn.execute(
                    f"SELECT COALESCE(external_category,'unclassified') AS c, count(*) AS n"
                    f" FROM ticket {where} GROUP BY c",
                    params,
                ).fetchall()
            }
            by_urgency = {
                (r["u"] or "unknown"): r["n"]
                for r in conn.execute(
                    f"SELECT COALESCE(urgency,'unknown') AS u, count(*) AS n"
                    f" FROM ticket {where} GROUP BY u",
                    params,
                ).fetchall()
            }
            rating_where = (
                f"{where} AND rating IS NOT NULL" if where else "WHERE rating IS NOT NULL"
            )
            ratings = [
                r["rating"]
                for r in conn.execute(
                    f"SELECT rating FROM ticket {rating_where}", params
                ).fetchall()
            ]
            # Exact per-row ok/not-ok (each ticket counted at most once; the two
            # sets are disjoint, so no double-count even when a row is both
            # unresolved and low-rated).
            oknok = conn.execute(
                f"SELECT"
                f" count(*) FILTER (WHERE status IN ('resolved','closed')"
                f"   AND (rating >= 4 OR rating IS NULL)) AS ok,"
                f" count(*) FILTER (WHERE status IN ('open','pending_human')"
                f"   OR rating <= 2) AS not_ok"
                f" FROM ticket {where}",
                params,
            ).fetchone()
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

    def save_report(self, report: SupportReport) -> SupportReport:
        with self._conn() as conn:
            conn.execute(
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

    def get_latest_report(self, tenant: str, scope: str = "tenant") -> SupportReport | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM support_report WHERE tenant_id = %s AND scope = %s"
                " ORDER BY created_at DESC LIMIT 1",
                (tenant, scope),
            ).fetchone()
            return self._report(row) if row else None

    def list_reports(self, tenant: str, *, limit: int = 20) -> list[SupportReport]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM support_report WHERE tenant_id = %s ORDER BY created_at DESC LIMIT %s",
                (tenant, limit),
            ).fetchall()
            return [self._report(r) for r in rows]

    # --- RAG knowledge base ------------------------------------------------
    def upsert_kb_chunks(
        self,
        tenant: str,
        kb_namespace: str,
        rows: list[tuple[str, str, str, list[float]]],
    ) -> int:
        """Idempotently upsert embedded KB chunks for one tenant namespace.

        Each row is (doc_id, chunk_id, text, embedding). The ON CONFLICT on the
        (tenant_id, kb_namespace, doc_id, chunk_id) unique index makes re-ingest
        overwrite text+embedding rather than duplicate. Parameterized SQL only;
        the embedding is bound as a ::vector param, never interpolated. Returns
        the number of rows upserted."""
        if not rows:
            return 0
        n = 0
        with self._conn() as conn:
            with conn.transaction():
                for doc_id, chunk_id, text, embedding in rows:
                    conn.execute(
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

    def kb_stats(self, tenant: str | None = None) -> dict[str, int]:
        """Chunk count per kb_namespace (optionally scoped to one tenant)."""
        where = "WHERE tenant_id = %s" if tenant is not None else ""
        params: tuple = (tenant,) if tenant is not None else ()
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT kb_namespace, count(*) AS n FROM kb_chunk {where}"
                f" GROUP BY kb_namespace ORDER BY kb_namespace",
                params,
            ).fetchall()
        return {r["kb_namespace"]: int(r["n"]) for r in rows}

    def kb_chunk_count(self) -> int:
        """Total KB chunk count across the whole DB (cheap, for /metrics.json)."""
        with self._conn() as conn:
            row = conn.execute("SELECT count(*) AS n FROM kb_chunk").fetchone()
        return int(row["n"]) if row else 0


def _vector_literal(vec: list[float]) -> str:
    """pgvector text literal '[a,b,c]' for a bound ::vector parameter."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"
