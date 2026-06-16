"""create_app wiring: /metrics.json contract, middleware counting, admin gate.

Uses FastAPI's TestClient (offline, in-process). No DB/LLM/network: /readyz is
not exercised so the DB ping is never called.
"""

from __future__ import annotations

import time

import jwt
from agentkit.config import BaseAgentSettings
from agentkit.server import create_app
from fastapi import HTTPException
from fastapi.testclient import TestClient


def _make_token(secret: str, role: str = "admin", aud: str | None = None) -> str:
    claims = {"sub": "op", "tenant": "acme", "role": role, "exp": int(time.time()) + 300}
    if aud:
        claims["aud"] = aud
    return jwt.encode(claims, secret, algorithm="HS256")


def test_metrics_open_when_no_secret_and_counts_requests():
    settings = BaseAgentSettings(agent_name="testagent", jwt_secret="")
    app = create_app(settings, title="testagent")

    @app.get("/boom")
    def boom():
        raise HTTPException(status_code=500, detail="kaboom")

    @app.get("/ok")
    def ok():
        return {"ok": True}

    client = TestClient(app, raise_server_exceptions=False)

    # baseline: healthz/metrics are uncounted
    r = client.get("/metrics.json")
    assert r.status_code == 200
    body = r.json()
    assert body["agent"] == "testagent"
    assert set(body) >= {
        "agent",
        "uptime_s",
        "error_rate_5m",
        "last_run",
        "llm_cost_usd_today",
        "custom",
    }
    assert body["last_run"] is None
    assert body["error_rate_5m"] == 0.0

    # 3 app requests, 1 of them a 500 -> error_rate 1/3
    client.get("/ok")
    client.get("/ok")
    client.get("/boom")
    body = client.get("/metrics.json").json()
    assert body["requests_5m"] == 3
    assert body["errors_5m"] == 1
    assert round(body["error_rate_5m"], 3) == round(1 / 3, 3)


def test_unhandled_exception_counts_as_error():
    settings = BaseAgentSettings(agent_name="t", jwt_secret="")
    app = create_app(settings)

    @app.get("/explode")
    def explode():
        raise RuntimeError("unhandled")

    client = TestClient(app, raise_server_exceptions=False)
    r = client.get("/explode")
    assert r.status_code == 500  # handled by agentkit exception handler
    body = client.get("/metrics.json").json()
    assert body["errors_5m"] == 1
    assert body["requests_5m"] == 1


def test_metrics_admin_gated_when_secret_set():
    secret = "s3cret"
    settings = BaseAgentSettings(agent_name="t", jwt_secret=secret)
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    # no token -> 401
    assert client.get("/metrics.json").status_code == 401
    # non-admin -> 403
    tok = _make_token(secret, role="viewer")
    assert (
        client.get("/metrics.json", headers={"Authorization": f"Bearer {tok}"}).status_code == 403
    )
    # admin -> 200
    tok = _make_token(secret, role="admin")
    r = client.get("/metrics.json", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200


def test_metrics_public_override_bypasses_gate():
    settings = BaseAgentSettings(agent_name="t", jwt_secret="s3cret")
    app = create_app(settings, metrics_public=True)
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/metrics.json").status_code == 200


def test_registry_accessible_on_app_state():
    settings = BaseAgentSettings(agent_name="t", jwt_secret="")
    app = create_app(settings)

    app.state.metrics.register("backlog", lambda: 42)

    async def _last():
        return {"ts": "2026-06-13T04:00:00Z", "status": "ok"}

    app.state.metrics.set_last_run_provider(_last)

    client = TestClient(app, raise_server_exceptions=False)
    body = client.get("/metrics.json").json()
    assert body["custom"]["backlog"] == 42
    assert body["last_run"]["status"] == "ok"
