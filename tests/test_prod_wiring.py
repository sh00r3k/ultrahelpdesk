"""Offline tests for the prod-readiness additions (Plan 5 §1.1/§1.3).

No real Postgres: the PgStore is faked for the lifespan swap, and the CLI's
tenant provisioning is exercised against a fake psycopg connection so secret
generation / idempotency / parameterized SQL are verified without infra.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from ultrahelpdesk import api, cli
from ultrahelpdesk.config import Settings
from ultrahelpdesk.store import InMemoryStore

# --- config flag ----------------------------------------------------------


def test_use_pg_store_default_false() -> None:
    assert Settings().use_pg_store is False


def test_use_pg_store_production_true() -> None:
    assert Settings(app_env="production").use_pg_store is True
    assert Settings(app_env="prod").use_pg_store is True
    assert Settings(app_env="development").use_pg_store is False


# --- lifespan store wiring -------------------------------------------------


def test_lifespan_dev_keeps_in_memory_store() -> None:
    before = api.store
    with patch.object(api.settings, "app_env", "development"):

        async def run() -> None:
            async with api.lifespan(api.app):
                pass

        asyncio.run(run())
    assert api.store is before
    assert isinstance(api.store, InMemoryStore)


def test_lifespan_prod_swaps_to_pg_store_and_inits_schema() -> None:
    """Prod lifespan swaps InMemoryStore → an async PgStore built over the
    agentkit pg_pool (both faked so no real Postgres is touched)."""
    from contextlib import asynccontextmanager

    class FakePg:
        def __init__(self, pool) -> None:
            self.pool = pool
            self.inited = False

        @classmethod
        async def create(cls, pool):
            store = cls(pool)
            store.inited = True
            return store

    fake_pool = object()

    @asynccontextmanager
    async def fake_pg_pool(settings, **kw):
        yield fake_pool

    original = api.store
    try:
        with (
            patch.object(api.settings, "app_env", "production"),
            patch.object(api.settings, "db_dsn", "postgres://x@h/helpdesk"),
            # Isolate the STORE swap from the background scheduler: disable it so
            # this test doesn't spin a real AsyncIOScheduler (scheduler wiring has
            # its own dedicated suite, test_scheduler.py).
            patch.object(api.settings, "scheduler_enabled", False),
            patch("agentkit.db.pg_pool", fake_pg_pool),
            patch.object(api, "PgStore", FakePg),
        ):

            async def run() -> None:
                async with api.lifespan(api.app):
                    assert isinstance(api.store, FakePg)
                    assert api.store.inited is True
                    assert api.store.pool is fake_pool
                    assert api.get_store() is api.store

            asyncio.run(run())
    finally:
        api.store = original  # don't leak the fake into other tests


# --- tenant provisioning ---------------------------------------------------


class _FakeConn:
    """Minimal psycopg-connection stand-in capturing executed SQL + params."""

    def __init__(self, existing_secret: str | None = None) -> None:
        self.existing_secret = existing_secret
        self.calls: list[tuple[str, tuple]] = []

    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()):  # type: ignore[no-untyped-def]
        self.calls.append((sql, params))

        class _Cur:
            def __init__(self, row: tuple | None) -> None:
                self._row = row

            def fetchone(self) -> tuple | None:
                return self._row

        if sql.strip().upper().startswith("SELECT HMAC_SECRET"):
            row = (self.existing_secret,) if self.existing_secret else None
            return _Cur(row)
        return _Cur(None)


def _provision_with_fake(conn: _FakeConn, **kwargs):  # type: ignore[no-untyped-def]
    # connect returns our fake; _provision_tenant runs the (idempotent) DDL +
    # upsert over it. No real DB and no PgStore involved.
    with patch("ultrahelpdesk.cli.psycopg.connect", return_value=conn):
        return cli._provision_tenant("dsn", **kwargs)


def test_tenant_add_generates_secret_and_inserts() -> None:
    conn = _FakeConn(existing_secret=None)
    tid, secret = _provision_with_fake(
        conn,
        tenant_id="acme",
        name="Acme",
        ai_mode="draft_only",
        kb_namespace=None,
        hmac_secret=None,
    )
    assert tid == "acme"
    assert len(secret) >= 32  # token_urlsafe(48) -> ample entropy
    # INSERT issued with parameterized values (no string interpolation of the id).
    insert = [c for c in conn.calls if "INSERT INTO tenant" in c[0]]
    assert len(insert) == 1
    sql, params = insert[0]
    assert "%s" in sql and "acme" in params and secret in params
    # kb_namespace defaults to the tenant id.
    assert "acme" in params


def test_tenant_add_idempotent_keeps_existing_secret() -> None:
    conn = _FakeConn(existing_secret="already-stored-secret")
    _, secret = _provision_with_fake(
        conn,
        tenant_id="demo",
        name="LLM Gateway",
        ai_mode="draft_only",
        kb_namespace="demo",
        hmac_secret=None,
    )
    assert secret == "already-stored-secret"


def test_tenant_add_explicit_secret_wins() -> None:
    conn = _FakeConn(existing_secret="old")
    # SEC-03: an explicitly-rotated secret must be >= 32 bytes (the provisioner
    # rejects shorter ones); use a realistic strong key here.
    rotated = "rotated-key-rotated-key-rotated-32b"
    _, secret = _provision_with_fake(
        conn,
        tenant_id="acme",
        name="Acme",
        ai_mode="autoresolve",
        kb_namespace=None,
        hmac_secret=rotated,
    )
    assert secret == rotated


def test_tenant_add_rejects_bad_ai_mode() -> None:
    conn = _FakeConn()
    try:
        _provision_with_fake(
            conn,
            tenant_id="x",
            name="x",
            ai_mode="bogus",
            kb_namespace=None,
            hmac_secret=None,
        )
        raise AssertionError("expected ValueError for bad ai_mode")
    except ValueError:
        pass
