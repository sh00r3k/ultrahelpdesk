import asyncio
import os
from logging.config import fileConfig

import pgvector.sqlalchemy
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# The PgStore schema lives once in store/tables.py (one MetaData) — import it so
# autogenerate diffs against the real tables (ADR-0006). Same metadata
# PgStore.init_schema and provision_schema_sync use.
from ultrahelpdesk.store.tables import metadata as target_metadata

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# DSN: prefer DATABASE_URL from the environment (the deploy/CI source of truth),
# rewritten to the SQLAlchemy postgresql+psycopg dialect so Alembic uses psycopg3
# like PgStore does. Falls back to alembic.ini's sqlalchemy.url.
_env_url = os.environ.get("DATABASE_URL")
if _env_url:
    if _env_url.startswith("postgresql://"):
        _env_url = "postgresql+psycopg://" + _env_url[len("postgresql://") :]
    elif _env_url.startswith("postgres://"):
        _env_url = "postgresql+psycopg://" + _env_url[len("postgres://") :]
    config.set_main_option("sqlalchemy.url", _env_url)

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    # pgvector hook: teach the dialect to reflect/render the `vector` type, else
    # autogenerate mis-renders the embedding column and `alembic check` fails.
    connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # The partial-unique ticket_external_idx and the ivfflat op-class index
        # are hand-written in the baseline; compare_type keeps VECTOR drift honest.
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """In this scenario we need to create an Engine
    and associate a connection with the context.

    """

    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""

    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
