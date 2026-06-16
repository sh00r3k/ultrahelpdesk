"""Applies a tenant's `ai_mode` to the AI graph output and drives the ticket
state machine. This is the seam between the LLM pipeline (graph.py) and
persistence (store/): `decide` is a pure policy function (easy to unit-test with
crafted TicketResults, no LLM), and `handle_user_message` is the glue that runs
the policy against an injected `invoke` callable + a Store.

Keeping `decide` pure and side-effect-free is deliberate: the §3 branching table
is the part most likely to be wrong, so it must be testable in isolation without
a graph, a store, or an API key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

from .config import AIMode
from .schemas import Role, Ticket, TicketResult, TicketStatus
from .store import Store


@dataclass
class Decision:
    """The orchestration verdict for one user message under a given ai_mode.

    Pure data: `handle_user_message` reads it to decide whether to persist an
    is_ai message and which status transition to apply.
    """

    invoke_graph: bool
    post_ai_message: bool
    ai_answer: str | None
    new_status: TicketStatus
    escalated: bool


# In autoresolve, the AI replies to the user ONLY when its resolution confidence is
# at least this high; below it the ticket is handed to a human operator (the draft
# is still saved for the operator). Product rule: "don't answer unless ~80% sure".
ANSWER_CONFIDENCE_THRESHOLD = 0.8


def decide(ai_mode: AIMode, result: TicketResult | None) -> Decision:
    """Map (ai_mode, graph result) → Decision, matching architecture §3 exactly.

    `result` is None iff the graph was not invoked (only the `off` branch). For
    the other modes the caller must have run the graph and pass its result.

    Invariant from §3: a guardrail block (surfaced as result.escalated) and
    classification.needs_human ALWAYS force pending_human, regardless of mode
    (except `off`, which never invokes the graph at all).
    """
    if ai_mode is AIMode.off:
        return Decision(
            invoke_graph=False,
            post_ai_message=False,
            ai_answer=None,
            new_status=TicketStatus.open,
            escalated=False,
        )

    # Both draft_only and autoresolve ran the graph; pull the answer if any.
    answer = result.resolution.answer if (result and result.resolution) else None

    if ai_mode is AIMode.draft_only:
        # The answer is saved as a draft (is_ai message) but the ticket waits for
        # a human to review/send → pending_human. Always.
        return Decision(
            invoke_graph=True,
            post_ai_message=True,
            ai_answer=answer,
            new_status=TicketStatus.pending_human,
            escalated=False,
        )

    # autoresolve: answer the user directly ONLY when confident enough
    # (>= ANSWER_CONFIDENCE_THRESHOLD); otherwise DON'T reply and hand off to a human.
    needs_human = bool(result and result.classification and result.classification.needs_human)
    res = result.resolution if result else None
    confidence = max(0.0, min(1.0, float(res.confidence))) if res else 0.0
    confident = bool(res and res.confident) and confidence >= ANSWER_CONFIDENCE_THRESHOLD
    no_resolution = result is None or result.resolution is None
    blocked_or_escalated = bool(result and result.escalated)

    if blocked_or_escalated or no_resolution or not confident or needs_human:
        # Not confident enough (or blocked / needs a human) → do NOT auto-answer the
        # user; an operator takes over. ai_answer is still carried so the caller can
        # store it as the operator's draft suggestion (never shown to the user here).
        return Decision(
            invoke_graph=True,
            post_ai_message=False,
            ai_answer=answer,
            new_status=TicketStatus.pending_human,
            escalated=True,
        )

    # Confident, unblocked, no human required → answer the user and resolve.
    return Decision(
        invoke_graph=True,
        post_ai_message=True,
        ai_answer=answer,
        new_status=TicketStatus.resolved,
        escalated=False,
    )


def triage_fields(result: TicketResult | None) -> tuple[str, str, str] | None:
    """Derive (intent, urgency, category) from a graph result for inline persist.

    Returns None when there is no classification to persist (e.g. ai_mode off, or a
    result with no classification) — the caller then leaves the ticket row's triage
    columns untouched. The intent label matches the batch analyzer's labelling
    (analysis._intent_label) so the inline path and the nightly batch agree, and the
    staff console shows the same intent/urgency/category badge immediately on a live
    message as it would after the batch ran. Persisting these is the support-intel
    triage ONLY — it never sends anything to the user (draft_only)."""
    if result is None or result.classification is None:
        return None
    from .analysis import _intent_label

    cls = result.classification
    return _intent_label(result), cls.urgency.value, cls.category.value


# --- state machine (architecture §2) -------------------------------------

VALID_TRANSITIONS: dict[TicketStatus, set[TicketStatus]] = {
    TicketStatus.open: {TicketStatus.pending_human, TicketStatus.resolved},
    TicketStatus.pending_human: {TicketStatus.resolved},
    TicketStatus.resolved: {TicketStatus.open, TicketStatus.closed},  # reopen / close
    TicketStatus.closed: set(),  # terminal
}


def assert_transition(old: TicketStatus, new: TicketStatus) -> None:
    """Raise ValueError if `old → new` is not a legal §2 transition.

    A no-op (old == new) is allowed so the orchestrator can re-apply the current
    status without special-casing (e.g. off mode keeps `open`).
    """
    if old == new:
        return
    if new not in VALID_TRANSITIONS.get(old, set()):
        raise ValueError(f"illegal ticket transition: {old} -> {new}")


# --- glue -----------------------------------------------------------------


async def handle_user_message(
    tenant: str,
    ticket_id: str,
    body: str,
    *,
    store: Store,
    ai_mode: AIMode,
    invoke: Callable[[str], Awaitable[TicketResult]],
) -> Ticket:
    """Persist a user message, run the ai_mode policy, apply the transition.

    `invoke` is injected (text → TicketResult) so tests pass a fake and no real
    LLM/graph runs. It is called ONLY when the policy says invoke_graph, so the
    `off` mode does zero LLM work. Returns the (possibly transitioned) ticket.

    Returns the unchanged ticket if `ticket_id` is missing / cross-tenant — the
    store's tenant scoping already returns None for foreign rows, so a failed
    add_message short-circuits without leaking existence.
    """
    ticket = await store.get_ticket(tenant, ticket_id)
    if ticket is None:
        # Foreign / missing ticket: do nothing, surface what we (don't) have.
        return ticket  # type: ignore[return-value]

    # `closed` is terminal (§2): no user message can move it. Don't post or
    # transition — return as-is. The API rejects this upstream with 409; this
    # guard keeps a direct orchestrator call from raising on the dead edge.
    if ticket.status is TicketStatus.closed:
        return ticket

    await store.add_message(
        tenant,
        ticket_id,
        author_role=Role.user,
        author_sub=ticket.opened_by,
        body=body,
        is_ai=False,
    )

    # §2 reopen edge: a user reply to a `resolved` ticket reopens it
    # (resolved → open) *before* the AI policy runs, so the policy's absolute
    # target (pending_human / resolved) is always a legal transition from
    # `open`. Without this, decide()'s pending_human target would be an illegal
    # resolved → pending_human jump and assert_transition would raise.
    if ticket.status is TicketStatus.resolved:
        reopened = await store.set_status(tenant, ticket_id, TicketStatus.open)
        if reopened is not None:
            ticket = reopened

    result = await invoke(body) if ai_mode is not AIMode.off else None
    decision = decide(ai_mode, result)

    # Inline triage persistence (Plan §2): the moment the graph classifies a live
    # message, write intent/urgency/category + the draft onto the ticket ROW so the
    # staff console shows the badges immediately, not only after the nightly batch.
    # This is the support-intel triage, NOT an outbound message — draft_only holds.
    triage = triage_fields(result)
    if triage is not None:
        intent, urgency, category = triage
        await store.set_intent_and_draft(
            tenant,
            ticket_id,
            intent=intent,
            urgency=urgency,
            category=category,
            draft=decision.ai_answer or "",
        )

    if decision.post_ai_message and decision.ai_answer is not None:
        # AI convention (steps 1-2): is_ai flag, author_sub="ai", role=manager.
        await store.add_message(
            tenant,
            ticket_id,
            author_role=Role.manager,
            author_sub="ai",
            body=decision.ai_answer,
            is_ai=True,
        )

    if decision.new_status != ticket.status:
        assert_transition(ticket.status, decision.new_status)
        updated = await store.set_status(tenant, ticket_id, decision.new_status)
        if updated is not None:
            ticket = updated

    # Refetch so the returned row reflects any inline triage we persisted above,
    # even when the status did not change (the local `ticket` snapshot predates
    # set_intent_and_draft). Falls back to the snapshot if the row vanished.
    if triage is not None:
        ticket = await store.get_ticket(tenant, ticket_id) or ticket

    return ticket
