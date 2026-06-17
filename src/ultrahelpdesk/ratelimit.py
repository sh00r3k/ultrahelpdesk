"""Rate limiting (SEC-05) — slowapi limiter, inert in development.

The auth/webhook surface (`current_principal`, `ops_guard`, and the HMAC
`/webhook/tickets/{tenant}` route) accepts unlimited attempts; an unthrottled
webhook POST also drives a DB upsert + SSE publish per request. This module
builds a single slowapi :class:`Limiter` and the helpers the composition/api
layer wires onto the app (``app.state.limiter`` + the 429 handler + middleware).

The limiter is **inert under development/tests**: `build_limiter` disables it
unless the app runs in a prod-like env (`settings.use_pg_store`), so the unit
suite — which drives the app via TestClient and never sets APP_ENV — sees no
throttling and stays deterministic. Per-route decorators stay no-ops when the
limiter is disabled, so the api group can annotate routes unconditionally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

if TYPE_CHECKING:
    from fastapi import FastAPI, Request, Response

    from .config import Settings

# Default limits (slowapi string syntax). The webhook is the loudest surface
# (each call upserts + publishes) so it is the most constrained; bearer/ops
# auth are throttled to blunt token-guessing without hurting real clients.
WEBHOOK_LIMIT = "60/minute"
AUTH_LIMIT = "120/minute"
OPS_LIMIT = "120/minute"


def tenant_or_ip_key(request: Request) -> str:
    """Rate-limit key: the path's `{tenant}` when present, else the client IP.

    Webhook routes carry the tenant in the path (`/webhook/tickets/{tenant}`);
    keying on it throttles a noisy tenant independently of source IP. Bearer
    routes have no path tenant pre-auth, so they fall back to the remote
    address — token-guessing is per-IP there anyway.
    """
    tenant = request.path_params.get("tenant")
    if tenant:
        return f"tenant:{tenant}"
    return f"ip:{get_remote_address(request)}"


def build_limiter(settings: Settings) -> Limiter:
    """Construct the app limiter, disabled outside prod-like envs.

    `enabled=False` makes every `@limiter.limit(...)` decorator a no-op, so the
    unit suite (development env) is never throttled while production
    (`use_pg_store`) enforces the limits.
    """
    return Limiter(
        key_func=tenant_or_ip_key,
        default_limits=[],
        enabled=settings.use_pg_store,
        headers_enabled=True,
    )


def _rate_limit_exceeded_handler(request: Request, exc: Exception) -> Response:
    """Return a 429 for a tripped limit. Signature matches FastAPI handlers."""
    from fastapi.responses import JSONResponse

    assert isinstance(exc, RateLimitExceeded)
    response = JSONResponse(
        status_code=429,
        content={"detail": f"rate limit exceeded: {exc.detail}"},
    )
    # slowapi's _inject_headers is untyped; it returns the same Response with
    # rate-limit headers injected.
    injected: Response = request.app.state.limiter._inject_headers(
        response, request.state.view_rate_limit
    )
    return injected


def install_rate_limiting(app: FastAPI, settings: Settings) -> Limiter:
    """Wire the limiter, its 429 handler, and the SlowAPI middleware onto `app`.

    Returns the limiter so callers can reference it from route decorators
    (`app.state.limiter.limit(...)`). Safe to call in any env — when disabled,
    the middleware and handler stay registered but never fire.
    """
    limiter = build_limiter(settings)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)
    return limiter
