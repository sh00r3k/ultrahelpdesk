"""Shared test fixtures (UHD-T06).

Consolidates the store-override + ops-token-mint + TestClient boilerplate that
was copy-pasted across the ops-gated API test modules (test_admin_intel,
test_admin_tickets, test_metrics_kb_api, ...). Each module still declares its own
`store` fixture (the seed data differs per file); the `client` fixture here
depends on whatever `store` the requesting module provides and wires the
FastAPI dependency override + the module-level `api.store` swap uniformly.

The token-mint helpers are exposed BOTH as plain functions (`mint_ops`,
`auth_header`) and as fixtures (`ops_token`, `auth`) so call sites can pick
whichever reads best. Fixtures avoid a cross-module import (the `tests/`
directory is intentionally not a package), so consuming them never depends on
import-mode/packaging details.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api

# The shared-fleet ops secret used to sign /admin/* tokens in the offline suite.
# >=32 bytes so it satisfies the SEC-03 production secret floor if ever asserted.
OPS_SECRET = "ops-shared-fleet-secret-at-least-32-bytes!!"


def mint_ops(role: str = "admin", *, sub: str | None = None, exp_in: int = 300) -> str:
    """Mint an ops/fleet JWT (signed with OPS_SECRET) for /admin/* routes."""
    claims: dict = {"role": role, "exp": int(time.time()) + exp_in}
    if sub is not None:
        claims["sub"] = sub
    return jwt.encode(claims, OPS_SECRET, algorithm="HS256")


def auth_header(token: str) -> dict[str, str]:
    """Bearer Authorization header for `token`."""
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def ops_secret() -> str:
    """The shared-fleet ops secret value (for tests that need it directly)."""
    return OPS_SECRET


@pytest.fixture
def ops_token() -> Callable[..., str]:
    """Callable that mints an ops JWT — `ops_token(role="manager", sub="op")`."""
    return mint_ops


@pytest.fixture
def auth() -> Callable[[str], dict[str, str]]:
    """Callable building a Bearer Authorization header from a token."""
    return auth_header


@pytest.fixture
def client(store, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A TestClient bound to the requesting module's `store` fixture.

    Sets `settings.ops_jwt_secret` to the shared OPS_SECRET, overrides
    `api.get_store`, and swaps the module-level `api.store` (some handlers still
    read it directly). Restores everything on teardown so modules can't leak the
    override into one another.
    """
    monkeypatch.setattr(api.settings, "ops_jwt_secret", OPS_SECRET)
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()
