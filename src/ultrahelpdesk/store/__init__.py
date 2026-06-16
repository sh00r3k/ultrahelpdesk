"""Persistence layer: a tenant-scoped Store Protocol + two implementations.

InMemoryStore (tests/dev) and PgStore (production, psycopg3) satisfy the same
contract; callers depend on `Store` and never on a concrete backend.
"""

from .base import Store
from .memory import InMemoryStore
from .pg import PgStore

__all__ = ["Store", "InMemoryStore", "PgStore"]
