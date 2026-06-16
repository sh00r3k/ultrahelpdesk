"""Composition root (ARCH-002): the ONLY module allowed to import concrete
adapters (`InMemoryStore` / `PgStore`).

Every other module depends on the `Store` Protocol; wiring a concrete backend to
the port happens here so the SQLAlchemy/Postgres swap is one-file and the HTTP
layer never names a backend. `build_store()` picks the adapter from settings
(`use_pg_store`); `seed_dev_tenant()` provisions the dev tenant into an in-memory
store ONLY (never under Postgres, where tenants are provisioned out-of-band via
`ultrahelpdesk tenant add`).

An import-linter `forbidden` contract bans `InMemoryStore`/`PgStore` imports
everywhere except this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import AIMode, settings
from .schemas import Tenant
from .store import InMemoryStore, Store

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool

    from .store import PgStore


def build_store() -> Store:
    """Build the in-process Store for the current env.

    Dev/tests get a seeded `InMemoryStore` (zero infra). Prod (`use_pg_store`)
    gets a real `PgStore`, but that needs an async pool and schema creation that
    only the lifespan owns — so prod wiring goes through `build_pg_store(pool)`
    from the lifespan instead. This synchronous builder returns the dev store and
    is what `api.store` binds at import time.
    """
    store: Store = InMemoryStore()
    seed_dev_tenant(store)
    return store


async def build_pg_store(
    pool: AsyncConnectionPool, store_cls: type[PgStore] | None = None
) -> Store:
    """Build the production `PgStore` against an already-open async pool.

    Called from the FastAPI lifespan (which owns the pool). The concrete adapter
    class is passed in by the caller (`api` re-exports `PgStore` so the lifespan
    and its offline tests can substitute a fake); when omitted it is imported
    lazily so a dev/test process never touches psycopg through this path. Tenants
    are provisioned out-of-band (`ultrahelpdesk tenant add`), NOT seeded.
    """
    if store_cls is None:
        from .store import PgStore

        store_cls = PgStore
    return await store_cls.create(pool)


def seed_dev_tenant(store: Store) -> None:
    """Seed the dev `DEFAULT_TENANT` into an in-memory store (SEC-04).

    No-op under `use_pg_store`: in prod the in-memory store is never served, so
    seeding a committed dev secret there is both useless and a leak. The dev
    secret is sourced from settings (`dev_hmac_secret`), never a committed literal.
    """
    if settings.use_pg_store:
        return
    store.add_tenant(
        Tenant(
            id="acme",
            name="Acme Inc",
            hmac_secret=settings.dev_hmac_secret,
            ai_mode=AIMode.off,
        )
    )
