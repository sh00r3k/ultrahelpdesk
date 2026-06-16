"""Draft+intent batch + insights — fully offline (fake invoke, fake embedder,
fake LLM). Asserts draft_only never sends to a user and reports persist."""

from __future__ import annotations

import pytest

from ultrahelpdesk.analysis import analyze_tenant
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.insights import generate_insights
from ultrahelpdesk.schemas import (
    Category,
    Classification,
    Insights,
    RecurringIssue,
    Resolution,
    SuspectedBug,
    Tenant,
    TicketResult,
    TicketStatus,
    Urgency,
)
from ultrahelpdesk.store import InMemoryStore

T = "acme"
SECRET = "y" * 40


@pytest.fixture
def store() -> InMemoryStore:
    s = InMemoryStore()
    s.add_tenant(Tenant(id=T, name="Acme", hmac_secret=SECRET, ai_mode=AIMode.draft_only))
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


# --- analysis -------------------------------------------------------------


async def test_analyze_classifies_unclassified(store):
    await _ingest(store, "a", "VPN won't connect")
    await _ingest(store, "b", "Billing question")
    done = await analyze_tenant(store, T, invoke=fake_invoke)
    assert done == 2
    t = (await store.list_tickets(T))[0]
    assert t.classified is True
    assert t.intent == "technical"
    assert t.urgency == "high"
    assert t.draft == "Try reinstalling."


async def test_analyze_skips_product_ai_classified(store):
    await _ingest(store, "a", "already triaged", draft="prebuilt", classified=True)
    done = await analyze_tenant(store, T, invoke=fake_invoke)
    assert done == 0
    assert (await store.list_tickets(T))[0].draft == "prebuilt"  # untouched


async def test_analyze_draft_never_sent_to_user(store):
    """The draft is stored on the ticket but no AI message is appended to the
    user-visible thread — draft_only NEVER answers the product user."""
    t = await _ingest(store, "a", "help me")
    await analyze_tenant(store, T, invoke=fake_invoke)
    msgs = await store.list_messages(T, t.id)
    assert [m.author_sub for m in msgs] == ["external"]  # original only
    assert not any(m.is_ai for m in msgs)


async def test_analyze_idempotent_second_run_noop(store):
    await _ingest(store, "a", "issue")
    await analyze_tenant(store, T, invoke=fake_invoke)
    assert await analyze_tenant(store, T, invoke=fake_invoke) == 0


# --- insights -------------------------------------------------------------


async def fake_embedder(texts):
    # deterministic: group by first char so similar prefixes cluster
    return [[float(ord(t[0]) if t else 0), 1.0, 0.0] for t in texts]


async def fake_llm(system, user) -> Insights:
    return Insights(
        top_recurring_issues=[
            RecurringIssue(title="VPN connect", count=3, example_ticket_ids=["a"])
        ],
        suspected_bugs=[SuspectedBug(title="iOS handshake", rationale="repeated", severity="high")],
        attention=["spike in technical"],
        quick_wins=["add FAQ"],
    )


async def test_insights_generates_and_persists(store):
    for i in range(3):
        await _ingest(store, f"v{i}", "VPN connection fails")
    await _ingest(store, "b1", "Billing invoice wrong")
    report = await generate_insights(store, T, embedder=fake_embedder, llm=fake_llm)
    assert report.id
    assert "VPN connect" in report.markdown
    assert "iOS handshake" in report.markdown
    assert report.stats["total"] == 4
    # persisted + retrievable as latest
    latest = await store.get_latest_report(T)
    assert latest is not None and latest.id == report.id


async def test_insights_embedding_failure_falls_back(store):
    await _ingest(store, "a", "VPN fails")
    await _ingest(store, "b", "Billing issue")

    async def boom(texts):
        raise RuntimeError("ollama down")

    report = await generate_insights(store, T, embedder=boom, llm=fake_llm)
    assert report.id  # still produced via category/intent fallback
    assert "VPN connect" in report.markdown


async def test_insights_no_tickets_still_reports(store):
    report = await generate_insights(store, T, embedder=fake_embedder, llm=fake_llm)
    assert report.stats["total"] == 0
    assert "Top recurring issues" in report.markdown


async def test_insights_llm_failure_degrades_gracefully(store):
    await _ingest(store, "a", "VPN fails")

    async def boom(system, user):
        raise RuntimeError("llm down")

    report = await generate_insights(store, T, embedder=fake_embedder, llm=boom)
    assert "LLM analysis unavailable" in report.markdown
