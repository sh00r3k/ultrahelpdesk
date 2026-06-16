"""Scheduler wiring tests (Plan §1 + §4).

The background batch pipeline must be (a) correctly registered as a daily cron
job, (b) runnable with injected fakes so no LLM/DB/clock is touched, (c) NEVER
started by the unit suite's TestClient lifespan, and (d) feed
last_analyze_at/last_insights_at into /metrics.json via the analyze/insights
passes' metric stamps. All offline."""

from __future__ import annotations

import pytest

from ultrahelpdesk import metrics
from ultrahelpdesk.config import AIMode, settings
from ultrahelpdesk.scheduler import DAILY_JOB_ID, register_jobs, run_daily_batch
from ultrahelpdesk.schemas import SupportReport, Tenant
from ultrahelpdesk.store import InMemoryStore


async def _noop_kb(s, t):
    return None


async def _analyze5(s, t):
    return 5


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id="acme", name="Acme", hmac_secret="x" * 40, ai_mode=AIMode.draft_only))
    s.add_tenant(Tenant(id="demo", name="LLM", hmac_secret="y" * 40, ai_mode=AIMode.draft_only))
    return s


class _FakeScheduler:
    """Captures add_job calls so the wiring is assertable without APScheduler."""

    def __init__(self) -> None:
        self.jobs: list[dict] = []
        self.started = False

    def add_job(self, func, trigger=None, **kwargs):
        self.jobs.append({"func": func, "trigger": trigger, "kwargs": kwargs})
        return kwargs.get("id")

    def start(self) -> None:
        self.started = True


# --- job registration -----------------------------------------------------


def test_register_jobs_registers_daily_cron(store):
    sched = _FakeScheduler()
    register_jobs(sched, store)
    assert len(sched.jobs) == 1
    job = sched.jobs[0]
    assert job["kwargs"]["id"] == DAILY_JOB_ID
    # CronTrigger built from settings (default 03:00). Stringify to assert h/m.
    trig = repr(job["trigger"])
    assert f"hour='{settings.scheduler_cron_hour}'" in trig
    assert f"minute='{settings.scheduler_cron_minute}'" in trig
    # not started by register_jobs — that's start_scheduler's job
    assert sched.started is False


async def test_registered_job_callable_runs_batch(store):
    """The callable handed to add_job must drive the per-tenant batch with the
    injected fakes (no real analyze/insights)."""
    seen: dict[str, list[str]] = {"analyze": [], "insights": [], "kb": []}

    async def fake_analyze(s, tenant):
        seen["analyze"].append(tenant)
        return 3

    async def fake_insights(s, tenant, days):
        seen["insights"].append(tenant)
        return SupportReport(
            id=f"rep-{tenant}",
            tenant_id=tenant,
            scope="tenant",
            period_start=_dt(),
            period_end=_dt(),
            markdown="",
            stats={},
            created_at=_dt(),
        )

    async def fake_kb(s, tenant):
        seen["kb"].append(tenant)

    sched = _FakeScheduler()
    register_jobs(sched, store, analyze=fake_analyze, insights=fake_insights, kb_refresh=fake_kb)
    # Pull the registered callable and invoke it as APScheduler would.
    await sched.jobs[0]["func"]()
    assert sorted(seen["analyze"]) == ["acme", "demo"]
    assert sorted(seen["insights"]) == ["acme", "demo"]
    assert sorted(seen["kb"]) == ["acme", "demo"]  # kb-refresh hook ran per tenant


# --- run_daily_batch behaviour --------------------------------------------


async def test_run_daily_batch_order_and_summary(store):
    """kb_refresh → analyze → insights, in that order, per tenant; summary carries
    classified count + report id."""
    calls: list[str] = []

    async def fake_kb(s, tenant):
        calls.append(f"kb:{tenant}")

    async def fake_analyze(s, tenant):
        calls.append(f"analyze:{tenant}")
        return 2

    async def fake_insights(s, tenant, days):
        calls.append(f"insights:{tenant}")
        return SupportReport(
            id=f"r-{tenant}",
            tenant_id=tenant,
            scope="tenant",
            period_start=_dt(),
            period_end=_dt(),
            markdown="",
            stats={},
            created_at=_dt(),
        )

    summary = await run_daily_batch(
        store, analyze=fake_analyze, insights=fake_insights, kb_refresh=fake_kb
    )
    # list_tenants is ordered by id -> acme, demo
    assert calls == [
        "kb:acme",
        "analyze:acme",
        "insights:acme",
        "kb:demo",
        "analyze:demo",
        "insights:demo",
    ]
    assert summary["acme"] == {"classified": 2, "report_id": "r-acme"}
    assert summary["demo"]["classified"] == 2


async def test_run_daily_batch_one_tenant_failure_isolated(store):
    """A failing tenant is logged + recorded but does not abort the others."""

    async def fake_analyze(s, tenant):
        if tenant == "acme":
            raise RuntimeError("boom")
        return 1

    async def fake_insights(s, tenant, days):
        return SupportReport(
            id=f"r-{tenant}",
            tenant_id=tenant,
            scope="tenant",
            period_start=_dt(),
            period_end=_dt(),
            markdown="",
            stats={},
            created_at=_dt(),
        )

    summary = await run_daily_batch(
        store, analyze=fake_analyze, insights=fake_insights, kb_refresh=_noop_kb
    )
    assert summary["acme"]["error"] == "analyze_failed"
    assert summary["demo"]["classified"] == 1  # other tenant unaffected


async def test_run_daily_batch_kb_failure_does_not_block(store):
    """A KB-refresh failure must not stop analyze/insights for that tenant."""

    async def bad_kb(s, tenant):
        raise RuntimeError("kb down")

    async def fake_insights(s, tenant, days):
        return SupportReport(
            id=f"r-{tenant}",
            tenant_id=tenant,
            scope="tenant",
            period_start=_dt(),
            period_end=_dt(),
            markdown="",
            stats={},
            created_at=_dt(),
        )

    summary = await run_daily_batch(
        store, analyze=_analyze5, insights=fake_insights, kb_refresh=bad_kb
    )
    assert summary["acme"]["classified"] == 5
    assert "error" not in summary["acme"]


# --- metrics wiring: real analyze/insights stamp the timestamps -----------


async def test_batch_feeds_metrics_timestamps(store):
    """run_daily_batch with the REAL analyze/insights (offline fakes for LLM via the
    graph not needed — analyze on an empty tenant still stamps mark_analyze, and
    generate_insights stamps mark_insights). Those are exactly what /metrics.json
    reports as last_analyze_at / last_insights_at."""
    metrics.reset()
    assert metrics.snapshot()["last_analyze_at"] is None
    assert metrics.snapshot()["last_insights_at"] is None
    # default analyze/insights: empty tenants => no LLM calls, but both stamp time.
    await run_daily_batch(store)
    snap = metrics.snapshot()
    assert snap["last_analyze_at"] is not None
    assert snap["last_insights_at"] is not None


# --- lifespan guard: suite NEVER starts a scheduler -----------------------


def test_unit_suite_does_not_run_scheduler():
    """Under the unit suite APP_ENV is unset, so run_scheduler is False and the
    FastAPI lifespan creates no AsyncIOScheduler."""
    assert settings.run_scheduler is False


def test_run_scheduler_flag_matrix():
    from ultrahelpdesk.config import Settings

    assert Settings().run_scheduler is False  # dev
    assert Settings(app_env="production").run_scheduler is True
    # explicit kill-switch even in prod (e.g. a non-leader replica)
    assert Settings(app_env="production", scheduler_enabled=False).run_scheduler is False


def test_lifespan_dev_starts_no_scheduler():
    """The dev lifespan must NOT call start_scheduler."""
    import asyncio
    from unittest.mock import patch

    from ultrahelpdesk import api

    with patch("ultrahelpdesk.scheduler.start_scheduler") as start:
        with patch.object(api.settings, "app_env", "development"):

            async def run():
                async with api.lifespan(api.app):
                    pass

            asyncio.run(run())
    start.assert_not_called()


def test_lifespan_prod_starts_scheduler_and_shuts_down():
    """The prod lifespan starts the scheduler on enter and shuts it down on exit —
    without a real AsyncIOScheduler (start_scheduler faked) or a real DB (the
    agentkit pg_pool + PgStore.create are faked so no Postgres is touched)."""
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import MagicMock, patch

    from ultrahelpdesk import api

    fake_sched = MagicMock()
    fake_pool = object()

    @asynccontextmanager
    async def fake_pg_pool(settings, **kw):
        yield fake_pool

    async def fake_create(pool):
        assert pool is fake_pool
        return _FakePg("dsn")

    original = api.store
    try:
        with (
            patch("ultrahelpdesk.scheduler.start_scheduler", return_value=fake_sched) as start,
            patch("agentkit.db.pg_pool", fake_pg_pool),
            patch.object(api.PgStore, "create", staticmethod(fake_create)),
            patch.object(api.settings, "app_env", "production"),
            patch.object(api.settings, "scheduler_enabled", True),
        ):

            async def run():
                async with api.lifespan(api.app):
                    pass

            asyncio.run(run())
        start.assert_called_once()
        fake_sched.shutdown.assert_called_once()
    finally:
        api.store = original


class _FakePg:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def init_schema(self) -> None:
        pass


def _dt():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
