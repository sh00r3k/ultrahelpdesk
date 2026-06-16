"""FastAPI app factory: consistent /healthz, /readyz, logging, error handling.

Agents call ``create_app(settings, lifespan=...)`` and mount their own routers.
This keeps every agent's operational surface identical so the reverse proxy and
monitoring can treat them uniformly.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from agentkit import db
from agentkit.auth import verify_token
from agentkit.metrics import MetricsRegistry
from agentkit.observability import get_logger, setup_observability

log = get_logger("agentkit.server")

# Paths excluded from the rolling request/error counters: liveness/readiness and
# the metrics surface itself, so a polling dashboard/monitor doesn't dominate the
# 5m window and so a failing /readyz isn't double-counted as an app error.
_UNCOUNTED_PATHS = frozenset({"/healthz", "/readyz", "/metrics.json"})


def create_app(
    settings,  # noqa: ANN001 - BaseAgentSettings
    *,
    title: str | None = None,
    lifespan: Callable | None = None,
    metrics_public: bool = False,
) -> FastAPI:
    setup_observability(settings)
    metrics = MetricsRegistry(settings.agent_name)

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        log.info("server.startup", agent=settings.agent_name, env=settings.env, port=settings.port)
        if lifespan is not None:
            async with lifespan(app):
                yield
        else:
            yield
        log.info("server.shutdown", agent=settings.agent_name)

    app = FastAPI(title=title or settings.agent_name, version="0.1.0", lifespan=_lifespan)
    # Stash the in-process metrics registry so routers/lifespans can register
    # custom metrics, a last_run provider, or the LLM usage object.
    app.state.metrics = metrics

    class _MetricsMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable]):
            counted = request.url.path not in _UNCOUNTED_PATHS
            if counted:
                metrics.record_request()
            try:
                response = await call_next(request)
            except Exception:
                # Unhandled exception -> counts as an error, then re-raise so the
                # registered exception handler still produces the 500 response.
                if counted:
                    metrics.record_error()
                raise
            if counted and response.status_code >= 500:
                metrics.record_error()
            return response

    app.add_middleware(_MetricsMiddleware)

    def _metrics_guard(authorization: str = Header(default="")) -> None:
        # Admin-gated when a JWT secret is configured (Plan 4 §3.2). Open only if
        # explicitly made public or if no secret is set (local/dev), so the
        # already-deployed monitoring agent keeps working unchanged.
        if metrics_public or not settings.jwt_secret:
            return
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            from agentkit.auth import AuthError

            raise AuthError("missing bearer token")
        principal = verify_token(
            token,
            secret=settings.jwt_secret,
            algorithms=settings.jwt_algorithms,
            audience=settings.jwt_audience,
        )
        if not principal.is_admin:
            from fastapi import HTTPException, status

            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="admin required")

    @app.get("/metrics.json", tags=["ops"])
    async def metrics_json(_: None = Depends(_metrics_guard)) -> JSONResponse:
        # Uniform observability surface consumed by the dashboard + meta-monitor.
        return JSONResponse(content=await metrics.snapshot())

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        # Liveness: process is up. Cheap, no I/O.
        return {"status": "ok", "agent": settings.agent_name}

    @app.get("/readyz", tags=["ops"])
    async def readyz() -> JSONResponse:
        # Readiness: dependencies reachable. Used by proxy/orchestrator before routing.
        checks = await db.ping(settings)
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"ready": ready, "checks": checks},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.error("server.unhandled", path=request.url.path, error=str(exc), exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    return app
