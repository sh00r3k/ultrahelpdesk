"""Adversarial red-team for orchestrator §3 ai_mode table + §2 state machine.

A passing test => the defense holds. A failing/erroring test => a real hole.
We craft TicketResult fixtures for every §3 branch, assert decide() output
EXACTLY, and try to drive handle_user_message into an illegal state.
"""

from __future__ import annotations

import pytest

from ultrahelpdesk.config import AIMode
from ultrahelpdesk.orchestrator import (
    VALID_TRANSITIONS,
    Decision,
    assert_transition,
    decide,
    handle_user_message,
)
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

# --- fixtures -------------------------------------------------------------


def _classification(needs_human: bool = False) -> Classification:
    return Classification(
        category=Category.technical,
        urgency=Urgency.low,
        language="en",
        needs_human=needs_human,
    )


def _result(
    *,
    answer: str | None = "here is the fix",
    confident: bool = True,
    needs_human: bool = False,
    escalated: bool = False,
    resolution: bool = True,
    classification: bool = True,
    confidence: float | None = None,
) -> TicketResult:
    conf = confidence if confidence is not None else (0.9 if confident else 0.1)
    res = None
    if resolution:
        res = Resolution(
            answer=answer if answer is not None else "", confident=confident, confidence=conf
        )
    cls = _classification(needs_human) if classification else None
    return TicketResult(
        ticket_id="t1",
        classification=cls,
        resolution=res,
        escalated=escalated,
    )


# --- §3: off --------------------------------------------------------------


def test_off_ignores_result_entirely():
    """off must never invoke graph, never post, stay open, regardless of result."""
    d = decide(AIMode.off, _result(confident=True))
    assert d == Decision(
        invoke_graph=False,
        post_ai_message=False,
        ai_answer=None,
        new_status=TicketStatus.open,
        escalated=False,
    )


def test_off_with_none_result():
    d = decide(AIMode.off, None)
    assert d.invoke_graph is False
    assert d.new_status is TicketStatus.open
    assert d.escalated is False


# --- §3: draft_only -------------------------------------------------------


def test_draft_only_confident_answer():
    d = decide(AIMode.draft_only, _result(answer="draft text", confident=True))
    assert d.invoke_graph is True
    assert d.post_ai_message is True
    assert d.ai_answer == "draft text"
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is False


def test_draft_only_even_when_needs_human():
    """needs_human in draft_only is still pending_human (same destination)."""
    d = decide(AIMode.draft_only, _result(needs_human=True))
    assert d.new_status is TicketStatus.pending_human
    assert d.post_ai_message is True


def test_draft_only_escalated_still_pending_human():
    d = decide(AIMode.draft_only, _result(escalated=True))
    assert d.new_status is TicketStatus.pending_human


# --- §3: autoresolve confident -> resolved --------------------------------


def test_autoresolve_confident_resolves():
    d = decide(AIMode.autoresolve, _result(answer="solved", confident=True))
    assert d == Decision(
        invoke_graph=True,
        post_ai_message=True,
        ai_answer="solved",
        new_status=TicketStatus.resolved,
        escalated=False,
    )


# --- §3: autoresolve unconfident -> pending_human -------------------------


def test_autoresolve_unconfident_pending_human():
    d = decide(AIMode.autoresolve, _result(confident=False))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


def test_autoresolve_no_resolution_pending_human():
    d = decide(AIMode.autoresolve, _result(resolution=False))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True
    assert d.ai_answer is None
    assert d.post_ai_message is False


def test_autoresolve_none_result_pending_human():
    """Defensive: None result under autoresolve must not crash or resolve."""
    d = decide(AIMode.autoresolve, None)
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


# --- §3: autoresolve needs_human forces pending_human ---------------------


def test_autoresolve_needs_human_forces_pending_human_even_if_confident():
    """confident=True but needs_human=True MUST NOT resolve."""
    d = decide(AIMode.autoresolve, _result(confident=True, needs_human=True))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


# --- §3: autoresolve guardrail block forces pending_human -----------------


def test_autoresolve_guardrail_block_forces_pending_human_even_if_confident():
    """escalated (guardrail block) but confident MUST NOT resolve."""
    d = decide(AIMode.autoresolve, _result(confident=True, escalated=True))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


def test_autoresolve_escalated_does_not_post_to_user():
    # An escalated (or low-confidence) ticket is NOT auto-answered to the user; the
    # draft is still carried (ai_answer) so the operator can use it, but
    # post_ai_message is False and the ticket waits for a human.
    d = decide(AIMode.autoresolve, _result(answer="partial", confident=True, escalated=True))
    assert d.post_ai_message is False
    assert d.ai_answer == "partial"
    assert d.new_status is TicketStatus.pending_human


# --- §2 state machine: legal transitions all allowed ----------------------


def test_all_legal_transitions_allowed():
    for old, news in VALID_TRANSITIONS.items():
        for new in news:
            assert_transition(old, new)  # must not raise


def test_noop_transition_allowed():
    for s in TicketStatus:
        assert_transition(s, s)


# --- §2 state machine: every illegal transition rejected ------------------


def test_every_illegal_transition_rejected():
    """Exhaustively assert that any (old,new) not in the table (and old!=new)
    raises ValueError. Catches an over-permissive table."""
    for old in TicketStatus:
        for new in TicketStatus:
            if old == new:
                continue
            legal = new in VALID_TRANSITIONS.get(old, set())
            if legal:
                continue
            with pytest.raises(ValueError):
                assert_transition(old, new)


@pytest.mark.parametrize(
    "old,new",
    [
        (TicketStatus.open, TicketStatus.closed),  # must go via resolved
        (TicketStatus.closed, TicketStatus.open),  # terminal
        (TicketStatus.closed, TicketStatus.resolved),
        (TicketStatus.closed, TicketStatus.pending_human),
        (TicketStatus.resolved, TicketStatus.pending_human),  # cannot regress
        (TicketStatus.pending_human, TicketStatus.open),  # no direct reopen
        (TicketStatus.pending_human, TicketStatus.closed),  # must resolve first
    ],
)
def test_named_illegal_transitions(old, new):
    with pytest.raises(ValueError):
        assert_transition(old, new)


# --- driving handle_user_message into an illegal state --------------------


def _seed():
    store = InMemoryStore()
    store.add_tenant(Tenant(id="acme", name="Acme", hmac_secret="s", ai_mode=AIMode.draft_only))
    return store


async def test_handle_user_message_off_no_transition_no_crash():
    store = _seed()
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")

    async def invoke(text):  # pragma: no cover - must never be called in off
        raise AssertionError("graph invoked under off mode")

    out = await handle_user_message(
        "acme", ticket.id, "more", store=store, ai_mode=AIMode.off, invoke=invoke
    )
    assert out.status is TicketStatus.open


async def test_handle_user_message_resolved_then_draft_only_illegal():
    """ADVERSARIAL: a ticket already 'resolved'; a user sends a new message under
    draft_only. decide() wants pending_human, but resolved->pending_human is
    ILLEGAL per §2. If the glue blindly calls assert_transition it raises
    ValueError (a 500 in the API). A robust impl must either reopen first or
    not crash. We assert it does NOT raise an unhandled ValueError."""
    store = _seed()
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")
    # force the ticket into resolved
    await store.set_status("acme", ticket.id, TicketStatus.resolved)

    async def invoke(text):
        return _result(answer="draft", confident=True)

    try:
        out = await handle_user_message(
            "acme",
            ticket.id,
            "I have a follow-up",
            store=store,
            ai_mode=AIMode.draft_only,
            invoke=invoke,
        )
    except ValueError as e:
        pytest.fail(
            f"handle_user_message crashed on resolved+draft_only user message: {e}. "
            "A user replying to a resolved ticket must reopen, not raise an illegal "
            "transition."
        )
    # whatever it does, the ticket must be in a valid post-state, never crash.
    assert out.status in {TicketStatus.pending_human, TicketStatus.open, TicketStatus.resolved}


async def test_handle_user_message_resolved_then_autoresolve_confident_illegal():
    """resolved ticket + autoresolve confident => decide wants 'resolved' (no-op,
    allowed). But if confident is False it wants pending_human -> illegal."""
    store = _seed()
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")
    await store.set_status("acme", ticket.id, TicketStatus.resolved)

    async def invoke(text):
        return _result(confident=False)  # -> pending_human

    try:
        out = await handle_user_message(
            "acme",
            ticket.id,
            "still broken",
            store=store,
            ai_mode=AIMode.autoresolve,
            invoke=invoke,
        )
    except ValueError as e:
        pytest.fail(f"handle_user_message crashed on resolved+autoresolve-unconfident: {e}")
    assert out.status in {TicketStatus.pending_human, TicketStatus.open, TicketStatus.resolved}


async def test_handle_user_message_pending_human_draft_only_noop_ok():
    """pending_human + draft_only => decide wants pending_human (no-op). Legal."""
    store = _seed()
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")
    await store.set_status("acme", ticket.id, TicketStatus.pending_human)

    async def invoke(text):
        return _result(answer="draft", confident=True)

    out = await handle_user_message(
        "acme",
        ticket.id,
        "ping",
        store=store,
        ai_mode=AIMode.draft_only,
        invoke=invoke,
    )
    assert out.status is TicketStatus.pending_human


async def test_handle_user_message_closed_ticket_user_message():
    """ADVERSARIAL: closed is terminal (no outgoing transitions). A user posting
    to a closed ticket under autoresolve unconfident wants pending_human, which
    is illegal from closed. Must not crash."""
    store = _seed()
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")
    await store.set_status("acme", ticket.id, TicketStatus.resolved)
    await store.set_status("acme", ticket.id, TicketStatus.closed)

    async def invoke(text):
        return _result(confident=False)

    try:
        out = await handle_user_message(
            "acme",
            ticket.id,
            "reopen pls",
            store=store,
            ai_mode=AIMode.autoresolve,
            invoke=invoke,
        )
    except ValueError as e:
        pytest.fail(f"handle_user_message crashed on closed ticket message: {e}")
    assert out.status in set(TicketStatus)


async def test_handle_user_message_foreign_ticket_returns_none():
    """Cross-tenant: a foreign ticket id must short-circuit (None), not crash."""
    store = _seed()
    store.add_tenant(Tenant(id="other", name="O", hmac_secret="s2"))
    ticket, _ = await store.create_ticket("other", subject="x", opened_by="u1", body="hi")

    async def invoke(text):  # pragma: no cover
        raise AssertionError("should not invoke for foreign ticket")

    out = await handle_user_message(
        "acme",
        ticket.id,
        "peek",
        store=store,
        ai_mode=AIMode.draft_only,
        invoke=invoke,
    )
    assert out is None


async def test_autoresolve_confident_drives_open_to_resolved_end_to_end():
    store = InMemoryStore()
    store.add_tenant(Tenant(id="acme", name="A", hmac_secret="s", ai_mode=AIMode.autoresolve))
    ticket, _ = await store.create_ticket("acme", subject="x", opened_by="u1", body="hi")

    async def invoke(text):
        return _result(answer="done", confident=True)

    out = await handle_user_message(
        "acme",
        ticket.id,
        "help",
        store=store,
        ai_mode=AIMode.autoresolve,
        invoke=invoke,
    )
    assert out.status is TicketStatus.resolved
    msgs = await store.list_messages("acme", ticket.id)
    assert any(m.is_ai and m.body == "done" for m in msgs)
