"""GET /metrics.json shape + counters, and the ops-gated /admin/kb/* endpoints.

Offline: InMemoryStore + a fake embedder injected by monkeypatching
kb_ingest._default_embedder, so /admin/kb/ingest exercises the real handler with
no Ollama/DB. Metrics counters are reset per test for isolation.
"""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api, metrics
from ultrahelpdesk.config import AIMode, settings
from ultrahelpdesk.schemas import Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore

T = "demo"
SECRET = "z" * 40
OPS = "ops-shared-fleet-secret-at-least-32-bytes!!"


async def fake_embed(texts):
    return [[float(len(t) % 7), 1.0, 0.5] for t in texts]


@pytest.fixture
async def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(
        Tenant(id=T, name="LLM", hmac_secret=SECRET, ai_mode=AIMode.draft_only, kb_namespace=T)
    )
    for i, st in enumerate([TicketStatus.open, TicketStatus.pending_human, TicketStatus.resolved]):
        await s.upsert_external_ticket(
            T,
            source=T,
            external_id=f"e{i}",
            subject="s",
            status=st,
            messages=[{"body": "hello"}],
        )
    return s


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "ops_jwt_secret", OPS)
    monkeypatch.setattr("ultrahelpdesk.kb_ingest._default_embedder", fake_embed)
    metrics.reset()
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()
    metrics.reset()


def _ops(role="admin"):
    tok = jwt.encode({"role": role, "exp": int(time.time()) + 300}, OPS, algorithm="HS256")
    return {"Authorization": f"Bearer {tok}"}


# --- /metrics.json --------------------------------------------------------


def test_metrics_json_shape(client):
    r = client.get("/metrics.json")
    assert r.status_code == 200
    body = r.json()
    assert body["agent"] == "ultrahelpdesk"
    assert set(body["tickets"]) == {"total", "open", "pending_human", "resolved", "closed"}
    assert body["tickets"]["total"] == 3
    assert body["tickets"]["open"] == 1 and body["tickets"]["pending_human"] == 1
    assert "uptime_s" in body and body["uptime_s"] >= 0
    assert body["error_rate_5m"] == 0.0  # no 5xx yet
    assert body["kb_chunks"] == 0
    assert body["last_analyze_at"] is None and body["last_insights_at"] is None


def test_metrics_public_no_auth_needed(client):
    assert client.get("/metrics.json").status_code == 200


def test_metrics_error_rate_tracks_5xx(client):
    metrics.reset()
    # one healthy + simulate two errors directly through the counter
    metrics.record_request(200)
    metrics.record_request(500)
    metrics.record_request(503)
    body = client.get("/metrics.json").json()
    # The scrape computes error_rate BEFORE the middleware records its own 200,
    # so at compute time it sees the 3 recorded requests: 2 errors / 3 = 0.6667.
    assert body["error_rate_5m"] == 0.6667


def test_metrics_reflects_kb_chunks_after_ingest(client):
    payload = {
        "kb_namespace": T,
        "tenant": T,
        "entries": [{"doc_id": "k", "question": "q", "answer": "a"}],
    }
    client.post("/admin/kb/ingest", json=payload, headers=_ops())
    body = client.get("/metrics.json").json()
    assert body["kb_chunks"] == 1


def test_metrics_marks_analyze(client):
    import ultrahelpdesk.analysis as analysis
    from ultrahelpdesk.schemas import TicketResult

    async def _fake_inv(text):
        return TicketResult(ticket_id="x")

    analysis._default_invoke = lambda *a, **k: _fake_inv
    client.post(f"/admin/analyze?tenant={T}", headers=_ops())
    body = client.get("/metrics.json").json()
    assert body["last_analyze_at"] is not None


# --- /admin/kb/ingest + stats --------------------------------------------


def test_kb_ingest_requires_ops(client):
    assert (
        client.post("/admin/kb/ingest", json={"kb_namespace": T, "entries": []}).status_code == 401
    )


def test_kb_ingest_and_stats(client):
    payload = {
        "kb_namespace": T,
        "tenant": T,
        "entries": [
            {"doc_id": "kb1", "question": "Reset?", "answer": "Settings."},
            {"doc_id": "kb2", "question": "Billing?", "answer": "Monthly."},
        ],
    }
    r = client.post("/admin/kb/ingest", json=payload, headers=_ops())
    assert r.status_code == 200
    body = r.json()
    assert body["chunks"] == 2 and body["upserted"] == 2 and body["kb_namespace"] == T
    # idempotent re-ingest
    r2 = client.post("/admin/kb/ingest", json=payload, headers=_ops())
    assert r2.json()["upserted"] == 2
    stats = client.get(f"/admin/kb/stats?tenant={T}", headers=_ops()).json()
    assert stats["namespaces"] == {T: 2}


def test_kb_stats_requires_ops(client):
    assert client.get("/admin/kb/stats").status_code == 401
