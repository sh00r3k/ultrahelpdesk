"""Background batch pipeline: a daily per-tenant analyze → insights run.

Production-hardening (Plan: §1). The helpdesk ingests tickets continuously via the
webhook, but the LLM-touching passes (classify+draft over newly ingested tickets,
then the insights report) are batched so cost and load stay bounded. This module
runs them on a schedule with APScheduler's AsyncIOScheduler, started in the
FastAPI lifespan.

Test/prod split — the scheduler is NEVER created during the unit suite:

* The lifespan only calls `start_scheduler` when `settings.run_scheduler` is True,
  which requires a prod-like APP_ENV (use_pg_store). The suite drives the app via
  TestClient without APP_ENV, so no AsyncIOScheduler is ever instantiated.
* The job *body* is a plain module-level function (`run_daily_batch`) that takes an
  injected store + the analyze/insights callables, so a test can register the jobs
  against a fake scheduler and invoke the callables directly — exercising the wiring
  with zero infra, no APScheduler clock, and no LLM.

draft_only invariant: the batch only persists intent + a DRAFT per ticket (via
analysis.analyze_tenant) and writes an insights report. It NEVER sends anything to
a product user — there is no outbound user path anywhere in this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Awaitable, Callable, Protocol

if TYPE_CHECKING:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

from agentkit import get_logger

from .config import settings
from .store import Store

log = get_logger("ultrahelpdesk.scheduler")

# Injectable seams so tests run fully offline. `AnalyzeFn` classifies+drafts a
# tenant's unclassified tickets (analysis.analyze_tenant); `InsightsFn` generates
# + persists the report (insights.generate_insights). `KbRefreshFn` is the
# KB-refresh hook — a place to re-seed/re-embed a tenant's KB before the analyze
# pass grounds drafts against it (default: a no-op that just logs). All async —
# the batch awaits them on the AsyncIOScheduler loop.
AnalyzeFn = Callable[[Store, str], Awaitable[int]]
InsightsFn = Callable[[Store, str, int], Awaitable[object]]
KbRefreshFn = Callable[[Store, str], Awaitable[None]]

# Stable APScheduler job id for the daily batch (one job fans out over tenants).
DAILY_JOB_ID = "ultrahelpdesk.daily_batch"


class SchedulerLike(Protocol):
    """The slice of APScheduler.AsyncIOScheduler the wiring uses. A fake in tests
    only needs `add_job` + `start`; this keeps `register_jobs` infra-free."""

    def add_job(
        self, func: Callable[..., object], trigger: object = ..., **kwargs: object
    ) -> object: ...

    def start(self) -> None: ...


def _make_default_analyze(pool: object | None = None) -> AnalyzeFn:
    async def _default_analyze(store: Store, tenant: str) -> int:
        from .analysis import analyze_tenant

        return await analyze_tenant(store, tenant, pool=pool)

    return _default_analyze


async def _default_analyze(store: Store, tenant: str) -> int:
    from .analysis import analyze_tenant

    return await analyze_tenant(store, tenant)


async def _default_insights(store: Store, tenant: str, period_days: int) -> object:
    from .insights import generate_insights

    return await generate_insights(store, tenant, period_days=period_days)


async def _default_kb_refresh(store: Store, tenant: str) -> None:
    """KB-refresh hook. The prod deploy can point this at a re-seed/re-embed of the
    tenant's KB from its integration source (e.g. the llm-gateway FAQ export) so
    drafts are always grounded in the freshest KB. Default is a logged no-op — the
    KB is otherwise refreshed out-of-band via `ultrahelpdesk kb ingest`."""
    log.debug("scheduler.kb_refresh_noop", tenant=tenant)


async def run_daily_batch(
    store: Store,
    *,
    analyze: AnalyzeFn = _default_analyze,
    insights: InsightsFn = _default_insights,
    kb_refresh: KbRefreshFn = _default_kb_refresh,
    period_days: int | None = None,
) -> dict[str, dict[str, object]]:
    """Run the daily pipeline for every tenant: kb_refresh → analyze → insights.

    Returns a per-tenant summary {tenant: {classified, report_id|error}} for logs
    and tests. A failure on one tenant is logged and does NOT abort the others —
    the batch is best-effort so a single bad tenant can't starve the fleet. The
    analyze/insights callables themselves stamp metrics.mark_analyze /
    mark_insights, which feed last_analyze_at / last_insights_at in /metrics.json.
    """
    days = period_days if period_days is not None else settings.scheduler_insights_period_days
    summary: dict[str, dict[str, object]] = {}
    for tenant in await store.list_tenants():
        tid = tenant.id
        entry: dict[str, object] = {}
        try:
            await kb_refresh(store, tid)
        except Exception:  # KB refresh failure must not block analyze/insights
            log.exception("scheduler.kb_refresh_failed", tenant=tid)
        try:
            entry["classified"] = await analyze(store, tid)
        except Exception:
            log.exception("scheduler.analyze_failed", tenant=tid)
            entry["error"] = "analyze_failed"
            summary[tid] = entry
            continue
        try:
            report = await insights(store, tid, days)
            entry["report_id"] = getattr(report, "id", None)
        except Exception:
            log.exception("scheduler.insights_failed", tenant=tid)
            entry["error"] = "insights_failed"
        summary[tid] = entry
    log.info("scheduler.daily_batch_complete", tenants=len(summary))
    return summary


def register_jobs(
    scheduler: SchedulerLike,
    store: Store,
    *,
    analyze: AnalyzeFn | None = None,
    insights: InsightsFn = _default_insights,
    kb_refresh: KbRefreshFn = _default_kb_refresh,
    pool: object | None = None,
) -> SchedulerLike:
    """Register the daily batch job on `scheduler` (does NOT start it).

    Split from `start_scheduler` so a test can pass a fake scheduler, assert the
    job was registered (id/trigger/cron), and pull the registered callable to run
    it against an InMemoryStore with fake analyze/insights — verifying the wiring
    without APScheduler's event loop or any LLM/DB. The cron is built from
    settings.scheduler_cron_hour/minute (default 03:00). The registered job is an
    async coroutine function (AsyncIOScheduler awaits it on its loop). When a
    shared DB `pool` is given the default analyze grounds drafts via pgvector."""
    from apscheduler.triggers.cron import CronTrigger

    if analyze is None:
        analyze = _make_default_analyze(pool) if pool is not None else _default_analyze

    trigger = CronTrigger(
        hour=settings.scheduler_cron_hour,
        minute=settings.scheduler_cron_minute,
    )

    async def _job() -> None:
        await run_daily_batch(store, analyze=analyze, insights=insights, kb_refresh=kb_refresh)

    scheduler.add_job(
        _job,
        trigger=trigger,
        id=DAILY_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
    )
    log.info(
        "scheduler.registered_daily_batch",
        job_id=DAILY_JOB_ID,
        hour=settings.scheduler_cron_hour,
        minute=settings.scheduler_cron_minute,
    )
    return scheduler


def start_scheduler(
    store: Store,
    *,
    analyze: AnalyzeFn | None = None,
    insights: InsightsFn = _default_insights,
    kb_refresh: KbRefreshFn = _default_kb_refresh,
    pool: object | None = None,
) -> AsyncIOScheduler:
    """Build an AsyncIOScheduler, register the daily job, start it, and return it.

    Called from the FastAPI lifespan ONLY when settings.run_scheduler is True
    (prod-like env). Returns the live scheduler so the lifespan can shut it down
    cleanly. Imported lazily so importing this module under tests never requires
    a running asyncio loop."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    scheduler = AsyncIOScheduler()
    register_jobs(
        scheduler, store, analyze=analyze, insights=insights, kb_refresh=kb_refresh, pool=pool
    )
    scheduler.start()
    log.info("scheduler.started")
    return scheduler
