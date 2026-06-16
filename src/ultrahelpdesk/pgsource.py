"""Optional bulk-backfill connector: read a product's support tables directly.

The primary integration is the webhook (products PUSH events). This is a thin
FALLBACK for one-off historical backfill when replaying through the webhook is
impractical — it reads the known product schemas (CTX) over a read-only DSN and
emits the same normalised rows the webhook produces, fed through the same
`upsert_external_ticket`. Exposed only behind `ultrahelpdesk backfill`.

Parameterised SQL only. Read-only: this connector never writes to the product DB.
"""

from __future__ import annotations

from typing import Any

import psycopg
from agentkit import get_logger
from psycopg.rows import dict_row

from .ingest import normalize_status
from .schemas import Role
from .store import Store

log = get_logger("ultrahelpdesk.pgsource")

# Row shape under ``row_factory=dict_row``: a mapping keyed by column name.
DictRow = dict[str, Any]


class PgSource:
    """Read a product's support tables and backfill into the helpdesk store."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _conn(self) -> psycopg.Connection[DictRow]:
        # autocommit + read-only intent; we only SELECT. dict_row so each fetched
        # row is a column-keyed mapping (typed via the Connection[DictRow] param).
        return psycopg.connect(self._dsn, row_factory=dict_row, autocommit=True)

    # --- acme ---------------------------------------------------------
    async def backfill_acme(self, store: Store, tenant: str = "acme", *, limit: int = 5000) -> int:
        """Backfill acme support_tickets/messages. Maps Russian status names
        and CSAT `rating` through the same normaliser as the webhook."""
        n = 0
        with self._conn() as conn:
            tickets = conn.execute(
                """
                SELECT t.id::text AS external_id, t.rating, t.created_at, t.updated_at,
                       t.user_id::text AS opened_by,
                       s.name AS status_name, c.name AS category_name
                FROM support_tickets t
                LEFT JOIN support_ticket_statuses s ON s.id = t.status_id
                LEFT JOIN support_ticket_categories c ON c.id = t.category_id
                ORDER BY t.created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            for t in tickets:
                msgs = conn.execute(
                    """
                    SELECT sender_id::text AS sender, message AS body, is_internal,
                           created_at
                    FROM support_ticket_messages
                    WHERE ticket_id = %s AND is_internal = FALSE
                    ORDER BY created_at
                    """,
                    (t["external_id"],),
                ).fetchall()
                await store.upsert_external_ticket(
                    tenant,
                    source=tenant,
                    external_id=t["external_id"],
                    subject=(msgs[0]["body"][:120] if msgs else "(no subject)"),
                    status=normalize_status(tenant, t["status_name"] or ""),
                    external_status=t["status_name"],
                    external_category=t["category_name"],
                    rating=t["rating"],
                    opened_by=t["opened_by"] or "external",
                    created_at=t["created_at"],
                    updated_at=t["updated_at"],
                    messages=[
                        {
                            "author_role": Role.user,
                            "author_sub": "user",
                            "body": m["body"],
                            "is_ai": False,
                            "created_at": m["created_at"],
                        }
                        for m in msgs
                    ],
                )
                n += 1
        log.info("backfill.acme", tickets=n, tenant=tenant)
        return n

    # --- demo ---------------------------------------------------------
    async def backfill_demo(self, store: Store, tenant: str = "demo", *, limit: int = 5000) -> int:
        """Backfill demo support_tickets/messages, passing through the
        existing AI triage fields (ai_suggested_reply/category) as product_ai."""
        n = 0
        with self._conn() as conn:
            tickets = conn.execute(
                """
                SELECT id::text AS external_id, status, category, ai_suggested_reply,
                       created_at, updated_at, user_id::text AS opened_by
                FROM support_tickets
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            for t in tickets:
                msgs = conn.execute(
                    """
                    SELECT author, body, created_at
                    FROM support_messages
                    WHERE ticket_id = %s
                    ORDER BY created_at
                    """,
                    (t["external_id"],),
                ).fetchall()
                ai_reply = t["ai_suggested_reply"]
                await store.upsert_external_ticket(
                    tenant,
                    source=tenant,
                    external_id=t["external_id"],
                    subject=(msgs[0]["body"][:120] if msgs else "(no subject)"),
                    status=normalize_status(tenant, t["status"] or ""),
                    external_status=t["status"],
                    external_category=t["category"],
                    opened_by=t["opened_by"] or "external",
                    created_at=t["created_at"],
                    updated_at=t["updated_at"],
                    draft=ai_reply,
                    classified=bool(ai_reply),
                    messages=[
                        {
                            "author_role": (Role.user if m["author"] == "user" else Role.manager),
                            "author_sub": m["author"],
                            "body": m["body"],
                            "is_ai": m["author"] in ("bot", "ai"),
                            "created_at": m["created_at"],
                        }
                        for m in msgs
                    ],
                )
                n += 1
        log.info("backfill.demo", tickets=n, tenant=tenant)
        return n
