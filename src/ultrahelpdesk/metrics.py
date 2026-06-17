"""Self-contained in-process metrics for the GET /metrics.json scrape surface.

The fleet monitor (acme-monitoring-agent) scrapes ``/metrics.json`` to bring the
helpdesk under monitoring alongside the other agents. Rather than depend on the
agentkit metrics middleware (the helpdesk is standalone, NOT agentkit), this is a
tiny self-contained counter set:

- ``uptime_s``      — seconds since process start.
- request counters  — total + 5xx, kept in a rolling 5-minute window so
  ``error_rate_5m`` reflects recent health, not lifetime average.
- ``last_analyze_at`` / ``last_insights_at`` — set by the analysis/insights paths
  so the monitor can tell a stalled batch pipeline from a healthy one.

Ticket counts and kb_chunks are read live from the Store at scrape time (cheap
aggregate queries), NOT counted here — counters only track in-process events the
Store can't see. Thread-safe via a single lock; the FastAPI threadpool runs sync
endpoints, so the middleware records from arbitrary threads.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

_START = time.monotonic()
_WINDOW_S = 300.0  # rolling 5-minute window for error_rate_5m

_lock = threading.Lock()
# Each entry: (monotonic_ts, is_error). Bounded by the window via prune.
_requests: deque[tuple[float, bool]] = deque()
_last_analyze_at: datetime | None = None
_last_insights_at: datetime | None = None
_over_budget_total: int = 0


def reset() -> None:
    """Clear all counters (test isolation)."""
    global _last_analyze_at, _last_insights_at, _over_budget_total
    with _lock:
        _requests.clear()
        _last_analyze_at = None
        _last_insights_at = None
        _over_budget_total = 0


def mark_over_budget() -> None:
    """Increment the count of tickets that exceeded the per-ticket cost budget."""
    global _over_budget_total
    with _lock:
        _over_budget_total += 1


def over_budget_total() -> int:
    """How many tickets have exceeded the per-ticket cost budget (since reset)."""
    with _lock:
        return _over_budget_total


def _prune(now: float) -> None:
    cutoff = now - _WINDOW_S
    while _requests and _requests[0][0] < cutoff:
        _requests.popleft()


def record_request(status_code: int) -> None:
    """Record one served request; status >= 500 counts as an error."""
    now = time.monotonic()
    with _lock:
        _prune(now)
        _requests.append((now, status_code >= 500))


def mark_analyze() -> None:
    """Stamp the last successful analyze batch (called by analysis.py)."""
    global _last_analyze_at
    with _lock:
        _last_analyze_at = datetime.now(timezone.utc)


def mark_insights() -> None:
    """Stamp the last insights report generation (called by insights.py)."""
    global _last_insights_at
    with _lock:
        _last_insights_at = datetime.now(timezone.utc)


def uptime_s() -> float:
    return round(time.monotonic() - _START, 3)


def error_rate_5m() -> float:
    """Fraction of 5xx responses over the rolling 5-minute window (0.0..1.0)."""
    now = time.monotonic()
    with _lock:
        _prune(now)
        total = len(_requests)
        if total == 0:
            return 0.0
        errors = sum(1 for _, is_err in _requests if is_err)
        return round(errors / total, 4)


def request_window_size() -> int:
    """How many requests are currently in the rolling window (for tests/debug)."""
    now = time.monotonic()
    with _lock:
        _prune(now)
        return len(_requests)


def snapshot() -> dict[str, Any]:
    """The non-Store portion of /metrics.json (counters + timestamps)."""
    with _lock:
        analyze = _last_analyze_at.isoformat() if _last_analyze_at else None
        insights = _last_insights_at.isoformat() if _last_insights_at else None
        over_budget = _over_budget_total
    return {
        "uptime_s": uptime_s(),
        "error_rate_5m": error_rate_5m(),
        "last_analyze_at": analyze,
        "last_insights_at": insights,
        "over_budget_total": over_budget,
    }
