"""Core ``Table`` metadata — the single source of truth for the Pg schema.

One ``MetaData()`` holding Core ``Table`` objects that mirror the legacy
boot-time ``DDL`` string in ``pg.py`` *exactly* (column names, types, nullability,
defaults, FKs, indexes). Both ``PgStore`` (query construction) and Alembic
(versioned schema) import this module, so the two never drift (ADR-0006).

Mirrored 1:1 from the old DDL:
  * ``tenant``           — id PK, name, hmac_secret, ai_mode default 'off',
                           kb_namespace default ''.
  * ``ticket``           — base columns + the nullable support-intelligence
                           columns (source/external_*/rating/intent/urgency/
                           draft) and ``classified`` NOT NULL default FALSE.
  * ``message``          — id PK, ticket_id FK, author_*/body/is_ai/created_at.
  * ``support_report``   — id PK, tenant_id, scope default 'tenant', period_*,
                           markdown, stats JSONB default {}, created_at.
  * ``kb_chunk``         — id PK + key columns, ``text``, ``embedding`` VECTOR(768),
                           created_at default now().

Indexes expressed here where reflectable (btree, the ivfflat cosine index, and
the partial-unique ``ticket_external_idx``). The non-reflectable bits — the
``vector`` extension and the RLS policies — are created by ``PgStore`` /
Alembic outside this metadata (see ``pg.py`` / ``alembic/``).
"""

from __future__ import annotations

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,  # noqa: F401  (kept available for future numeric columns)
    Boolean,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP

metadata = MetaData()

# TIMESTAMPTZ — psycopg returns timezone-aware datetimes, matching the prior
# raw-SQL round-trip (the schemas use aware datetimes throughout).
_TZ = TIMESTAMP(timezone=True)


tenant = Table(
    "tenant",
    metadata,
    Column("id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("hmac_secret", Text, nullable=False),
    Column("ai_mode", Text, nullable=False, server_default="off"),
    Column("kb_namespace", Text, nullable=False, server_default=""),
)


ticket = Table(
    "ticket",
    metadata,
    Column("id", Text, primary_key=True),
    Column("tenant_id", Text, ForeignKey("tenant.id"), nullable=False),
    Column("subject", Text, nullable=False),
    Column("status", Text, nullable=False, server_default="open"),
    Column("opened_by", Text, nullable=False),
    Column("created_at", _TZ, nullable=False),
    Column("updated_at", _TZ, nullable=False),
    # Support-intelligence columns (added via ALTER … ADD COLUMN IF NOT EXISTS):
    # all nullable except ``classified``.
    Column("source", Text),
    Column("external_id", Text),
    Column("external_status", Text),
    Column("external_category", Text),
    Column("rating", Integer),
    Column("intent", Text),
    Column("urgency", Text),
    Column("classified", Boolean, nullable=False, server_default=text("FALSE")),
    Column("draft", Text),
    Index("ticket_tenant_idx", "tenant_id"),
    # Partial unique index: the webhook upsert's ON CONFLICT target. WHERE clause
    # is hand-written (autogenerate can't reflect it).
    Index(
        "ticket_external_idx",
        "tenant_id",
        "source",
        "external_id",
        unique=True,
        postgresql_where=text("source IS NOT NULL AND external_id IS NOT NULL"),
    ),
)


message = Table(
    "message",
    metadata,
    Column("id", Text, primary_key=True),
    Column("ticket_id", Text, ForeignKey("ticket.id"), nullable=False),
    Column("author_role", Text, nullable=False),
    Column("author_sub", Text, nullable=False),
    Column("body", Text, nullable=False),
    Column("is_ai", Boolean, nullable=False, server_default=text("FALSE")),
    Column("created_at", _TZ, nullable=False),
    Index("message_ticket_idx", "ticket_id"),
)


support_report = Table(
    "support_report",
    metadata,
    Column("id", Text, primary_key=True),
    Column("tenant_id", Text, nullable=False),
    Column("scope", Text, nullable=False, server_default="tenant"),
    Column("period_start", _TZ, nullable=False),
    Column("period_end", _TZ, nullable=False),
    Column("markdown", Text, nullable=False),
    Column("stats", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("created_at", _TZ, nullable=False),
    Index(
        "support_report_tenant_idx",
        "tenant_id",
        "scope",
        text("created_at DESC"),
    ),
)


kb_chunk = Table(
    "kb_chunk",
    metadata,
    Column("id", Text, primary_key=True),
    Column("tenant_id", Text, nullable=False),
    Column("kb_namespace", Text, nullable=False),
    Column("doc_id", Text, nullable=False),
    Column("chunk_id", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("embedding", VECTOR(768)),
    Column("created_at", _TZ, nullable=False, server_default=text("now()")),
    Index(
        "kb_chunk_key_idx",
        "tenant_id",
        "kb_namespace",
        "doc_id",
        "chunk_id",
        unique=True,
    ),
    Index("kb_chunk_ns_idx", "tenant_id", "kb_namespace"),
    # ivfflat cosine index — op-class + lists are hand-specified (not reflectable).
    Index(
        "kb_chunk_embedding_idx",
        "embedding",
        postgresql_using="ivfflat",
        postgresql_with={"lists": 100},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    ),
)
