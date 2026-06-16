"""Dev-tasks → insights (decision 3) + the draft-ready realtime publish.

Offline: fake invoke, fake embedder, fake LLM. Asserts:
  - the analysis batch publishes a draft_ready staff event per classified ticket;
  - insights extracts a structured dev_tasks/issues array from bug/dev clusters;
  - issues persist into the report stats (what GET /admin/issues reads);
  - a fallback dev-task is derived when the LLM emits none.
"""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api
from ultrahelpdesk.analysis import analyze_tenant
from ultrahelpdesk.config import AIMode, settings
from ultrahelpdesk.events import EventHub, staff_channel
from ultrahelpdesk.insights import generate_insights
from ultrahelpdesk.schemas import (
    Category,
    Classification,
    DevTask,
    Insights,
    RecurringIssue,
    Resolution,
    Tenant,
    TicketResult,
    TicketStatus,
    Urgency,
)
from ultrahelpdesk.store import InMemoryStore

T = "demo"
SECRET = "q" * 40
OPS = "ops-shared-fleet-secret-at-least-32-bytes!!"


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T, name="LLM", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
    return s


async def _ingest(store, ext, body, **kw):
    return await store.upsert_external_ticket(
        T,
        source=T,
        external_id=ext,
        subject=body[:30],
        status=TicketStatus.open,
        messages=[{"body": body}],
        **kw,
    )


async def fake_invoke(text: str) -> TicketResult:
    return TicketResult(
        ticket_id="x",
        classification=Classification(
            category=Category.technical, urgency=Urgency.high, language="en", needs_human=False
        ),
        resolution=Resolution(answer="Try reinstalling.", confident=True),
    )


# --- draft-ready publish on analysis --------------------------------------


async def test_analyze_publishes_draft_ready(store, monkeypatch) -> None:
    """Each newly-classified ticket pushes a draft_ready event to the tenant's
    staff feed — the realtime DRAFT push-back. We swap the module hub for a
    local EventHub and capture what was published (direct publish, no loop)."""
    captured: list[dict] = []
    local = EventHub()
    orig_publish = local.publish
    local.publish = lambda ch, ev: (captured.append((ch, ev)), orig_publish(ch, ev))[1]  # type: ignore[assignment]
    monkeypatch.setattr("ultrahelpdesk.analysis.hub", local)

    await _ingest(store, "a", "VPN won't connect")
    done = await analyze_tenant(store, T, invoke=fake_invoke)
    assert done == 1
    drafts = [ev for ch, ev in captured if ev["type"] == "draft_ready"]
    assert len(drafts) == 1
    d = drafts[0]
    assert d["tenant"] == T
    assert d["draft"] == "Try reinstalling."
    assert d["urgency"] == "high"
    assert captured[0][0] == staff_channel(T)


# --- dev_tasks extraction in insights -------------------------------------


async def fake_embedder(texts):
    return [[float(ord(t[0]) if t else 0), 1.0, 0.0] for t in texts]


async def fake_llm_with_devtasks(system, user) -> Insights:
    # The user prompt must carry the dominant category so the analyst can target
    # dev clusters — assert the wiring fed it through.
    assert "category=" in user
    return Insights(
        top_recurring_issues=[
            RecurringIssue(title="VPN connect", count=3, example_ticket_ids=["a"])
        ],
        dev_tasks=[
            DevTask(
                title="Handshake fails on iOS",
                severity="high",
                count=3,
                example_ticket_ids=["a", "b"],
                suggested_fix="Pin TLS 1.3 cipher suite",
            )
        ],
        attention=["spike in technical"],
        quick_wins=["add FAQ"],
    )


async def test_insights_extracts_dev_tasks_and_persists(store) -> None:
    for i in range(3):
        await _ingest(store, f"v{i}", "VPN connection fails", external_category="technical")
    report = await generate_insights(store, T, embedder=fake_embedder, llm=fake_llm_with_devtasks)
    # markdown carries the dev-tasks section
    assert "Dev tasks (from bug/dev tickets)" in report.markdown
    assert "Handshake fails on iOS" in report.markdown
    # structured issues persisted into stats (what GET /admin/issues returns)
    issues = report.stats["issues"]
    assert len(issues) == 1
    assert issues[0]["title"] == "Handshake fails on iOS"
    assert issues[0]["severity"] == "high"
    assert issues[0]["suggested_fix"] == "Pin TLS 1.3 cipher suite"


async def test_insights_devtasks_fallback_from_clusters(store) -> None:
    """When the LLM emits no dev_tasks, a deterministic backlog is derived from
    bug/dev-category clusters so engineering always has something to act on."""
    for i in range(5):
        await _ingest(store, f"t{i}", "App crashes on startup", external_category="technical")
    await _ingest(store, "b1", "How do I change my plan?", external_category="how_to")

    async def llm_no_devtasks(system, user) -> Insights:
        return Insights(top_recurring_issues=[], dev_tasks=[])

    report = await generate_insights(store, T, embedder=fake_embedder, llm=llm_no_devtasks)
    issues = report.stats["issues"]
    # The fake embedder lumps everything into one cluster; its dominant category
    # is technical (5 of 6), so it surfaces as one high-severity dev task. The
    # point: a dev/bug-dominated cluster yields a fallback task with no LLM.
    assert len(issues) == 1
    assert issues[0]["severity"] == "high"  # cluster >= 5 → high
    assert issues[0]["count"] >= 5


# --- GET /admin/issues ----------------------------------------------------


@pytest.fixture
def ops_client(store, monkeypatch):
    monkeypatch.setattr(settings, "ops_jwt_secret", OPS)
    old = api.store
    api.store = store
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.store = old
    api.app.dependency_overrides.clear()


def _ops_token(role: str = "admin") -> str:
    return jwt.encode({"role": role, "exp": int(time.time()) + 300}, OPS, algorithm="HS256")


def test_admin_issues_404_before_report(ops_client) -> None:
    r = ops_client.get(
        f"/admin/issues?tenant={T}", headers={"Authorization": f"Bearer {_ops_token()}"}
    )
    assert r.status_code == 404


async def test_admin_issues_returns_persisted(ops_client, store) -> None:
    for i in range(3):
        await _ingest(store, f"v{i}", "VPN connection fails", external_category="technical")
    await generate_insights(store, T, embedder=fake_embedder, llm=fake_llm_with_devtasks)
    r = ops_client.get(
        f"/admin/issues?tenant={T}", headers={"Authorization": f"Bearer {_ops_token()}"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["tenant"] == T
    assert body["issues"][0]["title"] == "Handshake fails on iOS"


def test_admin_issues_requires_ops(ops_client) -> None:
    assert ops_client.get(f"/admin/issues?tenant={T}").status_code == 401
