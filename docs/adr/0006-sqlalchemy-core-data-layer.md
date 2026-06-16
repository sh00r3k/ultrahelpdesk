# ADR-0006 — Data layer: raw psycopg3 now → SQLAlchemy Core (planned)

Status: Proposed · Date: 2026-06-13

## Context

The `PgStore` adapter is hand-written, parameterized psycopg3 SQL over an
`AsyncConnectionPool`. It is correct and tenant-safe (every method filters by
`tenant_id`; RLS is a DB-level backstop — SEC-02), but raw SQL is verbose and
the query strings are not composable/typed.

## Decision (direction)

Migrate the SQL behind `store/base.py` from raw psycopg3 to **SQLAlchemy Core**
(the query builder, **not** the ORM). The migration is scoped entirely behind
the unchanged `Store` Protocol so the web/graph layers do not change — the
Protocol seam is what makes the swap safe (ARCH-011). The psycopg-touching
adapters (`store/pg.py`, `pgsource.py`, `rag/pg_retriever.py`) move under an
`adapters/` subpackage so the import-linter forbidden contracts can target the
layer (ARCH-009).

This is **planned, not yet done.** It is gated on the data-layer typing/VO work
and a real Postgres contract suite (testcontainers) as a safety net.

## Consequences

- Typed, composable queries; one place to add SQLAlchemy.
- Large blast radius — deferred until the Pg contract suite exists.

See also: `store/base.py`, `store/pg.py`, `docs/roadmap.md`.
