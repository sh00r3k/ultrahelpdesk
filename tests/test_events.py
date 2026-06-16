"""EventHub pub/sub unit tests — the in-process SSE broker (events.py).

Pure asyncio, no FastAPI/HTTP: a subscriber receives events published after it
subscribed, channels are isolated (tenant isolation), and a finished subscriber
deregisters so no queue leaks. These guard the realtime backbone the SSE
endpoints and the write-path publishes ride on."""

from __future__ import annotations

import asyncio

import pytest

from ultrahelpdesk.events import (
    EventHub,
    draft_ready_event,
    message_event,
    staff_channel,
    status_event,
    ticket_channel,
    ticket_new_event,
)


async def _first(hub: EventHub, channel: str) -> dict:
    """Subscribe, then return the first event (with a timeout so a missed
    publish fails loudly instead of hanging the suite)."""
    agen = hub.subscribe(channel)
    # Drive the generator to the first `await q.get()` so the queue is registered
    # before we publish (otherwise the publish races the subscription).
    task = asyncio.ensure_future(agen.__anext__())
    await asyncio.sleep(0)  # let subscribe() register its queue
    return task


@pytest.mark.asyncio
async def test_subscriber_receives_published_event() -> None:
    hub = EventHub()
    ch = ticket_channel("acme", "t1")
    task = await _first(hub, ch)
    hub.publish(ch, message_event("acme", "t1", {"body": "hi"}))
    ev = await asyncio.wait_for(task, timeout=1.0)
    assert ev["type"] == "message"
    assert ev["ticket_id"] == "t1"
    assert ev["message"]["body"] == "hi"


@pytest.mark.asyncio
async def test_channel_isolation_no_crosstalk() -> None:
    """An event on one channel is never delivered to another channel's
    subscriber — the same mechanism that keeps tenants isolated."""
    hub = EventHub()
    a = await _first(hub, staff_channel("tenantA"))
    b = await _first(hub, staff_channel("tenantB"))
    hub.publish(staff_channel("tenantA"), ticket_new_event("tenantA", {"id": "x"}))
    ev_a = await asyncio.wait_for(a, timeout=1.0)
    assert ev_a["tenant"] == "tenantA"
    # B must NOT have received tenantA's event.
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(b, timeout=0.1)
    b.cancel()


@pytest.mark.asyncio
async def test_multiple_subscribers_same_channel_all_get_it() -> None:
    hub = EventHub()
    ch = staff_channel("acme")
    a = await _first(hub, ch)
    b = await _first(hub, ch)
    assert hub.subscriber_count(ch) == 2
    hub.publish(
        ch,
        draft_ready_event(
            "acme",
            "t9",
            draft="try X",
            intent="technical+human",
            urgency="high",
            category="technical",
        ),
    )
    for task in (a, b):
        ev = await asyncio.wait_for(task, timeout=1.0)
        assert ev["type"] == "draft_ready"
        assert ev["draft"] == "try X"


@pytest.mark.asyncio
async def test_unsubscribe_deregisters_queue() -> None:
    hub = EventHub()
    ch = ticket_channel("acme", "t1")
    agen = hub.subscribe(ch)
    # Drive to the first await so the queue is registered, then publish + consume
    # one event so the generator is parked cleanly at `await q.get()`.
    task = asyncio.ensure_future(agen.__anext__())
    await asyncio.sleep(0)
    assert hub.subscriber_count(ch) == 1
    hub.publish(ch, status_event("acme", "t1", "resolved"))
    await asyncio.wait_for(task, timeout=1.0)
    # Closing the generator runs its finally: → deregisters the queue.
    await agen.aclose()
    assert hub.subscriber_count(ch) == 0


@pytest.mark.asyncio
async def test_event_after_subscribe_only() -> None:
    """No history: an event published BEFORE subscribing is not replayed (the
    SSE generators send their own store snapshot for that)."""
    hub = EventHub()
    ch = ticket_channel("acme", "t1")
    hub.publish(ch, status_event("acme", "t1", "resolved"))  # nobody listening
    task = await _first(hub, ch)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(task, timeout=0.1)
    task.cancel()


def test_publish_threadsafe_without_loop_is_direct() -> None:
    """With no bound running loop, publish_threadsafe falls back to a direct
    publish so sync unit tests (and the sync write paths they call) still work."""
    hub = EventHub()

    async def run() -> dict:
        ch = staff_channel("acme")
        agen = hub.subscribe(ch)
        task = asyncio.ensure_future(agen.__anext__())
        await asyncio.sleep(0)
        # No bind_loop() called → publish_threadsafe must publish directly.
        hub.publish_threadsafe(ch, ticket_new_event("acme", {"id": "z"}))
        return await asyncio.wait_for(task, timeout=1.0)

    ev = asyncio.run(run())
    assert ev["ticket"]["id"] == "z"
