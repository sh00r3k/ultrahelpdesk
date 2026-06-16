"""Ops-authenticated support-intelligence admin endpoints: stats/insights/analyze.

Ops token is signed with settings.ops_jwt_secret (the shared fleet secret), as in
the existing /admin/overview. Graph + report generation are exercised through the
real handlers but with the in-memory store and an injected fake invoke."""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.config import AIMode, settings
from ultrahelpdesk.schemas import (
    Category,
    Classification,
    Resolution,
    Tenant,
    TicketResult,
    TicketStatus,
    Urgency,
)
from ultrahelpdesk.store import InMemoryStore

T = "acme"
SECRET = "z" * 40
OPS = "ops-shared-fleet-secret-at-least-32-bytes!!"


@pytest.fixture
async def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
    for i, st in enumerate([TicketStatus.open, TicketStatus.resolved, TicketStatus.closed]):
        await s.upsert_external_ticket(
            T,
            source=T,
            external_id=f"e{i}",
            subject="s",
            status=st,
            external_category="technical",
            rating=(5 if st is TicketStatus.resolved else None),
            messages=[{"body": "VPN problem here"}],
        )
    return s


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "ops_jwt_secret", OPS)
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


def _ops_token(role: str = "admin") -> str:
    return jwt.encode({"role": role, "exp": int(time.time()) + 300}, OPS, algorithm="HS256")


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


def fake_invoke_dep(s=None):
    async def _invoke(text: str) -> TicketResult:
        return TicketResult(
            ticket_id="x",
            classification=Classification(
                category=Category.technical,
                urgency=Urgency.medium,
                language="en",
                needs_human=False,
            ),
            resolution=Resolution(answer="draft", confident=True),
        )

    return _invoke


# --- auth gate ------------------------------------------------------------


def test_stats_requires_ops(client):
    assert client.get("/admin/stats").status_code == 401


def test_stats_rejects_user_role(client):
    tok = _ops_token(role="user")
    assert client.get("/admin/stats", headers=_h(tok)).status_code == 403


# --- stats ----------------------------------------------------------------


def test_admin_stats_fleet(client):
    r = client.get("/admin/stats", headers=_h(_ops_token()))
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert body["tenant"] is None


def test_admin_stats_tenant(client):
    r = client.get(f"/admin/stats?tenant={T}", headers=_h(_ops_token()))
    body = r.json()
    assert body["tenant"] == T and body["total"] == 3
    assert body["resolution_rate"] == round(2 / 3, 4)  # resolved + closed


# --- analyze --------------------------------------------------------------


def test_admin_analyze(client):
    api.app.dependency_overrides[api.get_invoke] = fake_invoke_dep
    # analyze_tenant builds its own invoker; monkeypatch analysis default instead
    import ultrahelpdesk.analysis as analysis

    analysis._default_invoke = lambda *a, **k: fake_invoke_dep()
    r = client.post(f"/admin/analyze?tenant={T}", headers=_h(_ops_token()))
    assert r.status_code == 200
    assert r.json()["classified"] == 3


# --- insights -------------------------------------------------------------


def test_admin_insights_404_before_generate(client):
    r = client.get(f"/admin/insights?tenant={T}", headers=_h(_ops_token()))
    assert r.status_code == 404


def test_admin_generate_then_get_insights(client, monkeypatch):
    import ultrahelpdesk.insights as ins

    async def _embed(texts):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(ins, "_real_embed", _embed)

    async def _llm(system, user):
        return ins.Insights()

    monkeypatch.setattr(ins, "_default_llm", _llm)
    r = client.post(f"/admin/insights/generate?tenant={T}&period=30d", headers=_h(_ops_token()))
    assert r.status_code == 200 and r.json()["report_id"]
    g = client.get(f"/admin/insights?tenant={T}", headers=_h(_ops_token()))
    assert g.status_code == 200
    assert "markdown" in g.json() and g.json()["stats"]["total"] == 3


# --- widget ---------------------------------------------------------------


def test_widget_embed_js(client):
    r = client.get("/widget/embed.js")
    assert r.status_code == 200
    assert "application/javascript" in r.headers["content-type"]
    assert "ULTRAHELPDESK_BASEURL" in r.text


def test_widget_demo_page(client):
    r = client.get("/widget/")
    assert r.status_code == 200 and "ultrahelpdesk widget" in r.text
