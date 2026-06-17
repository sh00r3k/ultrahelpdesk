"""Draft+intent batch: classify + draft ingested tickets in draft_only.

Reuses the EXISTING classify→retrieve→resolve graph (graph.py) over the first
user message of each unclassified ticket, then persists intent/urgency/category/
draft via `store.set_intent_and_draft`. The draft is NEVER sent to a user — it is
stored for a human/analyst and surfaced in stats + insights only.

Cost is capped two ways: only `only_unclassified=True` tickets are processed,
and a `limit` bounds the batch. The graph invoker is injected (default builds the
real graph) so tests pass a fake — no LLM, no embeddings, fully offline.
"""

from __future__ import annotations

import inspect
from typing import Awaitable, Callable, cast

from agentkit import get_logger

from .events import draft_ready_event, hub, staff_channel
from .rag import InMemoryRetriever, Retriever
from .schemas import Role, TicketResult
from .store import Store

log = get_logger("ultrahelpdesk.analysis")


# How the graph result becomes an intent label. Intent is intentionally a free
# text field; we derive a compact label from category + needs_human so the
# clustering/insights pass has something coherent to group on even before
# embeddings run.
def _intent_label(result: TicketResult) -> str:
    cls = result.classification
    if cls is None:
        return "unknown"
    base = cls.category.value
    if cls.needs_human:
        base += "+human"
    return base


def _default_invoke(
    retriever: Retriever | None = None, *, tenant: str | None = None
) -> Callable[..., Awaitable[TicketResult]]:
    """Build the real graph invoker (text → TicketResult). Imported lazily so
    importing this module never pulls in the LLM client in tests.

    When Langfuse tracing is enabled the invoke attaches a CallbackHandler tagged
    with tenant + ticket_id (so the batch's traces are findable); disabled it
    attaches nothing and the graph runs exactly as before."""
    from .graph import TicketState, build_graph, to_result

    graph = build_graph(retriever or InMemoryRetriever())

    async def _invoke(text: str, ticket_id: str = "tkt_analysis") -> TicketResult:
        from .observability import run_config

        state: TicketState = {"ticket_id": ticket_id, "text": text}
        # ainvoke's default (v1) overload is typed dict[str, Any] | Any; the graph
        # actually returns the TicketState channel dict, so narrow for to_result.
        out = cast(
            "TicketState",
            await graph.ainvoke(
                state,
                config=run_config(tenant=tenant, ticket_id=ticket_id, run_name="analysis-batch"),
            ),
        )
        return to_result(out)

    return _invoke


async def _run_invoke(
    run: Callable[..., Awaitable[TicketResult]], text: str, ticket_id: str
) -> TicketResult:
    """Call the graph invoker, passing `ticket_id` only if it accepts a 2nd arg.

    The real default invoke takes (text, ticket_id) so its Langfuse trace is
    tagged per ticket; injected fakes (tests) take just (text). We decide by
    inspecting the signature — never by catching TypeError, so a genuine arg
    error inside the graph is not silently swallowed."""
    try:
        params = inspect.signature(run).parameters
        accepts_two = len(
            [
                p
                for p in params.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
            ]
        ) >= 2 or any(p.kind is p.VAR_POSITIONAL for p in params.values())
    except (TypeError, ValueError):
        accepts_two = False
    return await (run(text, ticket_id) if accepts_two else run(text))


async def _first_user_body(store: Store, tenant: str, ticket_id: str) -> str | None:
    for m in await store.list_messages(tenant, ticket_id):
        if m.author_role is Role.user and not m.is_ai:
            return m.body
    return None


async def _tenant_retriever(store: Store, tenant: str, *, pool: object | None = None) -> Retriever:
    """Pick the retriever for a tenant's draft pass: pgvector KB in prod (scoped
    to the tenant's kb_namespace) or the in-memory lexical retriever in tests/dev.
    Reads the tenant's kb_namespace from the store so drafts are grounded in the
    right namespace (Plan 5 §1.3)."""
    from .rag.pg_retriever import tenant_retriever

    t = await store.get_tenant(tenant)
    ns = (t.kb_namespace if t else "") or tenant
    return tenant_retriever(tenant, ns, pool=pool)


async def analyze_tenant(
    store: Store,
    tenant: str,
    *,
    invoke: Callable[[str], Awaitable[TicketResult]] | None = None,
    limit: int = 200,
    pool: object | None = None,
) -> int:
    """Classify+draft up to `limit` unclassified tickets for `tenant`.

    Returns the number of tickets newly classified. Tickets carrying a product's
    own AI triage are already `classified=True` and are skipped (we don't re-draft
    what the product drafted). Subject-only tickets with no user message are also
    skipped so we never burn an LLM call on empty text.

    When `invoke` is not supplied the graph is built with a tenant-scoped
    retriever (pgvector KB in prod) so drafts are grounded in that tenant's KB.
    """
    # When no invoke is injected we build the real graph bound to this tenant so
    # the per-ticket Langfuse trace (if enabled) carries tenant + ticket_id.
    run = invoke or _default_invoke(
        await _tenant_retriever(store, tenant, pool=pool), tenant=tenant
    )
    pending = await store.list_tickets_for_analysis(tenant, only_unclassified=True)
    done = 0
    for ticket in pending[:limit]:
        body = await _first_user_body(store, tenant, ticket.id) or ticket.subject
        if not body or not body.strip():
            continue
        try:
            # The real default invoke accepts (text, ticket_id) so its trace is
            # tagged per ticket; an injected/fake invoke (tests) keeps the plain
            # (text)->TicketResult contract — fall back when it rejects ticket_id.
            result = await _run_invoke(run, body, ticket.id)
        except Exception:  # one bad ticket must not abort the batch
            log.exception("analyze.graph_failed", ticket_id=ticket.id)
            continue
        cls = result.classification
        draft = (
            result.resolution.answer
            if result.resolution is not None
            else (result.escalation_summary or "")
        )
        intent = _intent_label(result)
        urgency = cls.urgency.value if cls else "unknown"
        category = cls.category.value if cls else "other"
        await store.set_intent_and_draft(
            tenant,
            ticket.id,
            intent=intent,
            urgency=urgency,
            category=category,
            draft=draft,
        )
        # Realtime DRAFT push-back: surface the freshly-attached draft on the
        # tenant's operator feed so a human can review it the moment it exists.
        # draft_only — this only NOTIFIES; it never sends the draft to the user.
        hub.publish_threadsafe(
            staff_channel(tenant),
            draft_ready_event(
                tenant,
                ticket.id,
                draft=draft,
                intent=intent,
                urgency=urgency,
                category=category,
            ),
        )
        done += 1
    from . import metrics

    metrics.mark_analyze()
    log.info("analyze.complete", tenant=tenant, classified=done, pending=len(pending))
    return done
