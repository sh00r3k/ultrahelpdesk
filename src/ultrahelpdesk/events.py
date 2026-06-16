"""In-process async pub/sub hub for SSE fan-out (support-migration realtime).

The helpdesk is the support BACKEND for product tenants (e.g. demo): the
user widget streams its own ticket thread, and the staff console streams a live
new-ticket + AI-draft feed. Both are powered by Server-Sent Events, and this
module is the broker between the synchronous write paths (api.py creating
messages / flipping status / attaching a draft) and the long-lived SSE
generators that push those events to connected clients.

Channels (string keys):

  ``ticket:{tenant}:{ticket_id}``
      Thread events for ONE ticket — new messages and status changes. The user
      widget subscribes to its own ticket; an operator viewing a thread can too.

  ``staff:{tenant}``
      Operator feed for a whole tenant — a new ticket arriving and a draft
      becoming ready for review (the realtime DRAFT push-back).

Design — single uvicorn worker:
    Each subscriber gets its own ``asyncio.Queue``; ``publish`` does a
    non-blocking ``put_nowait`` to every queue on the channel. The hub keeps no
    history: a subscriber only sees events published after it subscribed (the
    SSE generators send an initial snapshot from the store themselves). All
    state lives in this process's event loop, so it is correct for ONE worker.

    MULTI-WORKER SCALE PATH (documented, not implemented): with >1 uvicorn
    worker a publish in worker A would not reach a subscriber pinned to worker
    B. Swap this in-process hub for Redis pub/sub — ``publish`` does
    ``redis.publish(channel, json)`` and ``subscribe`` consumes a
    ``redis.pubsub().subscribe(channel)`` async iterator. The public API here
    (``publish`` / ``subscribe`` / the event-builder helpers) is intentionally
    the exact surface a Redis-backed ``EventHub`` would expose, so callers in
    api.py do not change.

Events are plain JSON-serialisable dicts ``{"type": str, ...}``; the SSE layer
in api.py serialises them and sets the SSE ``event:`` field from ``type``.
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator


def ticket_channel(tenant: str, ticket_id: str) -> str:
    """Channel name for one ticket's thread events."""
    return f"ticket:{tenant}:{ticket_id}"


def staff_channel(tenant: str) -> str:
    """Channel name for a tenant's operator feed (new tickets + drafts)."""
    return f"staff:{tenant}"


class EventHub:
    """A minimal in-process fan-out broker keyed by channel name.

    Thread-safety: all access goes through the running asyncio event loop;
    ``publish`` only ever does ``Queue.put_nowait`` (never awaits), so it is safe
    to call from inside a sync request handler via a tiny shim that schedules it
    on the loop. We keep the data structures plain dicts because mutation only
    happens from loop-affine coroutines + the publish shim.
    """

    def __init__(self, *, max_queue: int = 1000) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._max_queue = max_queue
        self._loop: asyncio.AbstractEventLoop | None = None

    # --- publish -----------------------------------------------------------
    def publish(self, channel: str, event: dict[str, Any]) -> None:
        """Fan ``event`` out to every current subscriber of ``channel``.

        Non-blocking: a slow/abandoned subscriber whose queue is full simply
        drops the event (``QueueFull`` is swallowed) rather than stalling the
        write path — the SSE generator reconnects with a fresh store snapshot.
        """
        for q in list(self._subscribers.get(channel, ())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Drop for this lagging subscriber; never block a write path.
                continue

    # --- subscribe ---------------------------------------------------------
    async def subscribe(self, channel: str) -> AsyncIterator[dict[str, Any]]:
        """Async-iterate events published to ``channel`` after subscribing.

        Registers a private queue, yields events as they arrive, and always
        deregisters on exit (client disconnect / cancellation) so no queue
        leaks. The caller (the SSE generator) is responsible for any keepalive
        timeout — here we simply await the next event.
        """
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.setdefault(channel, set()).add(q)
        try:
            while True:
                yield await q.get()
        finally:
            subs = self._subscribers.get(channel)
            if subs is not None:
                subs.discard(q)
                if not subs:
                    self._subscribers.pop(channel, None)

    def publish_threadsafe(self, channel: str, event: dict[str, Any]) -> None:
        """Publish from OUTSIDE the event loop (a sync def endpoint / worker).

        FastAPI runs ``def`` (non-async) handlers in a threadpool, so a write
        path there is not on the loop and must not touch the queues directly.
        We hop back onto the loop with ``call_soon_threadsafe``. When there is
        no running loop (pure unit test calling a sync handler with no SSE), we
        fall back to a direct ``publish`` — queues are plain objects and the
        test owns the loop, so this stays correct and never raises.
        """
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self.publish, channel, event)
        else:
            self.publish(channel, event)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Remember the serving loop so ``publish_threadsafe`` can hop onto it.

        Called once from the FastAPI lifespan. Optional: without it,
        ``publish_threadsafe`` degrades to a direct publish, which is what the
        sync unit tests rely on.
        """
        self._loop = loop

    # --- introspection (tests) --------------------------------------------
    def subscriber_count(self, channel: str) -> int:
        """How many live subscribers a channel has (used by tests/health)."""
        return len(self._subscribers.get(channel, ()))


# --- event builders --------------------------------------------------------
# Centralised so the JSON shapes are defined in one place and stay in sync with
# whatever the widget / staff console parse. Each returns a dict with a "type".


def message_event(tenant: str, ticket_id: str, message: dict[str, Any]) -> dict[str, Any]:
    """A new message arrived in a ticket thread (user/staff/ai-draft turn)."""
    return {
        "type": "message",
        "tenant": tenant,
        "ticket_id": ticket_id,
        "message": message,
    }


def status_event(tenant: str, ticket_id: str, status: str) -> dict[str, Any]:
    """A ticket changed status (open/pending_human/resolved/closed)."""
    return {
        "type": "status",
        "tenant": tenant,
        "ticket_id": ticket_id,
        "status": status,
    }


def ticket_new_event(tenant: str, ticket: dict[str, Any]) -> dict[str, Any]:
    """A new ticket appeared for a tenant (staff feed)."""
    return {"type": "ticket_new", "tenant": tenant, "ticket": ticket}


def draft_ready_event(
    tenant: str,
    ticket_id: str,
    *,
    draft: str,
    intent: str | None,
    urgency: str | None,
    category: str | None,
) -> dict[str, Any]:
    """An AI draft + intent is ready for operator review (staff feed).

    This is the realtime DRAFT push-back: the operator console renders it inline
    so a human can edit/send. draft_only — the helpdesk NEVER auto-sends it.
    """
    return {
        "type": "draft_ready",
        "tenant": tenant,
        "ticket_id": ticket_id,
        "draft": draft,
        "intent": intent,
        "urgency": urgency,
        "category": category,
    }


# Process-wide singleton. api.py imports this; tests can construct their own
# EventHub for isolation, or subscribe to this one before publishing.
hub = EventHub()
