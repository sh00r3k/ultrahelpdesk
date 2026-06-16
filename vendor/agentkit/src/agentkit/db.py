"""Async Postgres pool + Redis client on the shared `agent_backend` cluster.

Each agent gets its own database (created by infra/bootstrap.sql) and its own
Redis DB index. Connection objects are created once per process via the
lifespan helpers and reused.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from psycopg_pool import AsyncConnectionPool

from agentkit.observability import get_logger

log = get_logger("agentkit.db")


@asynccontextmanager
async def pg_pool(settings, *, min_size: int = 1, max_size: int = 10):  # noqa: ANN001
    """Async Postgres connection pool, opened for the duration of the context.

    Wire into FastAPI lifespan::

        async with pg_pool(settings) as pool:
            app.state.pool = pool
            yield
    """
    pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True},
    )
    await pool.open(wait=True)
    log.info("db.pg_pool_open", db=settings.database_name, max_size=max_size)
    try:
        yield pool
    finally:
        await pool.close()
        log.info("db.pg_pool_closed", db=settings.database_name)


def redis_client(settings) -> aioredis.Redis:  # noqa: ANN001
    return aioredis.from_url(settings.redis_url, decode_responses=True)


async def ping(settings) -> dict[str, bool]:
    """Readiness probe: are Postgres and Redis reachable? Used by /readyz."""
    status = {"postgres": False, "redis": False}
    try:
        async with await _one_conn(settings) as conn:
            await conn.execute("SELECT 1")
        status["postgres"] = True
    except Exception as exc:  # noqa: BLE001 - report, don't crash the probe
        log.warning("db.pg_ping_failed", error=str(exc))
    try:
        r = redis_client(settings)
        await r.ping()
        await r.aclose()
        status["redis"] = True
    except Exception as exc:  # noqa: BLE001
        log.warning("db.redis_ping_failed", error=str(exc))
    return status


async def _one_conn(settings):  # noqa: ANN001
    import psycopg

    return await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
