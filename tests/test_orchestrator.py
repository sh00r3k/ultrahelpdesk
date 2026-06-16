"""Orchestrator tests: the §3 ai_mode branching (pure `decide`), the §2 state
machine (`assert_transition`), and the `handle_user_message` glue end-to-end
against an InMemoryStore with a fake `invoke` (no LLM, no Postgres)."""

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
    Role,
    Tenant,
    TicketResult,
    TicketStatus,
    Urgency,
)
from ultrahelpdesk.store import InMemoryStore

# --- helpers --------------------------------------------------------------


def _classification(needs_human: bool = False) -> Classification:
    return Classification(
        category=Category.how_to,
        urgency=Urgency.low,
        language="en",
        needs_human=needs_human,
    )


def _result(
    *,
    confident: bool = True,
    answer: str | None = "Here is your answer.",
    escalated: bool = False,
    needs_human: bool = False,
    resolution: bool = True,
    confidence: float | None = None,
) -> TicketResult:
    conf = confidence if confidence is not None else (0.9 if confident else 0.1)
    res = (
        Resolution(answer=answer or "", citations=[], confident=confident, confidence=conf)
        if resolution
        else None
    )
    return TicketResult(
        ticket_id="t1",
        classification=_classification(needs_human),
        resolution=res,
        escalated=escalated,
    )


# --- decide(): §3 branching -----------------------------------------------


def test_decide_off_never_invokes_and_stays_open() -> None:
    d = decide(AIMode.off, None)
    assert d == Decision(
        invoke_graph=False,
        post_ai_message=False,
        ai_answer=None,
        new_status=TicketStatus.open,
        escalated=False,
    )


def test_decide_draft_only_posts_draft_and_pends() -> None:
    d = decide(AIMode.draft_only, _result(answer="Draft text", confident=True))
    assert d.invoke_graph is True
    assert d.post_ai_message is True
    assert d.ai_answer == "Draft text"
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is False


def test_decide_draft_only_pends_even_when_unconfident() -> None:
    # draft_only is always pending_human, regardless of confidence/escalation.
    d = decide(AIMode.draft_only, _result(confident=False, escalated=True))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is False


def test_decide_autoresolve_confident_resolves() -> None:
    d = decide(AIMode.autoresolve, _result(confident=True, answer="Solved!"))
    assert d.post_ai_message is True
    assert d.ai_answer == "Solved!"
    assert d.new_status is TicketStatus.resolved
    assert d.escalated is False


def test_decide_autoresolve_unconfident_escalates() -> None:
    d = decide(AIMode.autoresolve, _result(confident=False))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True
    # Not confident enough → do NOT auto-answer the user (operator takes over).
    assert d.post_ai_message is False


def test_decide_autoresolve_needs_human_escalates() -> None:
    d = decide(AIMode.autoresolve, _result(confident=True, needs_human=True))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


def test_decide_autoresolve_guardrail_block_escalates() -> None:
    # Guardrail block surfaces as escalated=True with no resolution.
    d = decide(
        AIMode.autoresolve,
        _result(resolution=False, escalated=True, answer=None),
    )
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True
    # No answer to post when the resolution is absent.
    assert d.post_ai_message is False
    assert d.ai_answer is None


def test_decide_autoresolve_no_resolution_escalates() -> None:
    d = decide(AIMode.autoresolve, _result(resolution=False, answer=None))
    assert d.new_status is TicketStatus.pending_human
    assert d.escalated is True


# --- assert_transition(): §2 state machine --------------------------------


@pytest.mark.parametrize(
    "old,new",
    [
        (TicketStatus.open, TicketStatus.pending_human),
        (TicketStatus.open, TicketStatus.resolved),
        (TicketStatus.pending_human, TicketStatus.resolved),
        (TicketStatus.resolved, TicketStatus.open),  # reopen
        (TicketStatus.resolved, TicketStatus.closed),
    ],
)
def test_legal_transitions_allowed(old: TicketStatus, new: TicketStatus) -> None:
    assert_transition(old, new)  # no raise


@pytest.mark.parametrize(
    "old,new",
    [
        (TicketStatus.open, TicketStatus.closed),  # must pass through resolved
        (TicketStatus.pending_human, TicketStatus.open),
        (TicketStatus.pending_human, TicketStatus.closed),
        (TicketStatus.resolved, TicketStatus.pending_human),
        (TicketStatus.closed, TicketStatus.open),  # terminal
        (TicketStatus.closed, TicketStatus.resolved),
    ],
)
def test_illegal_transitions_raise(old: TicketStatus, new: TicketStatus) -> None:
    with pytest.raises(ValueError):
        assert_transition(old, new)


def test_noop_transition_allowed() -> None:
    for s in TicketStatus:
        assert_transition(s, s)  # re-applying current status is fine


def test_valid_transitions_table_matches_spec() -> None:
    assert VALID_TRANSITIONS[TicketStatus.closed] == set()  # terminal
    assert TicketStatus.pending_human in VALID_TRANSITIONS[TicketStatus.open]
    assert TicketStatus.open in VALID_TRANSITIONS[TicketStatus.resolved]


# --- handle_user_message(): glue end-to-end -------------------------------


async def _store_with_ticket(ai_mode: AIMode = AIMode.off) -> tuple[InMemoryStore, str]:
    store = InMemoryStore()
    store.add_tenant(Tenant(id="acme", name="Acme", hmac_secret="s", ai_mode=ai_mode))
    ticket, _ = await store.create_ticket(
        "acme", subject="Help", opened_by="user_1", body="initial"
    )
    return store, ticket.id


async def test_handle_off_adds_user_message_no_ai_stays_open() -> None:
    store, tid = await _store_with_ticket()
    calls: list[str] = []

    async def fake_invoke(text: str) -> TicketResult:
        calls.append(text)  # must NOT be called in off mode
        return _result()

    ticket = await handle_user_message(
        "acme", tid, "another question", store=store, ai_mode=AIMode.off, invoke=fake_invoke
    )
    assert calls == []  # graph never invoked
    assert ticket.status is TicketStatus.open
    msgs = await store.list_messages("acme", tid)
    assert [m.body for m in msgs] == ["initial", "another question"]
    assert all(not m.is_ai for m in msgs)


async def test_handle_draft_only_posts_ai_draft_and_pends() -> None:
    store, tid = await _store_with_ticket(AIMode.draft_only)

    async def fake_invoke(text: str) -> TicketResult:
        return _result(answer="suggested reply", confident=True)

    ticket = await handle_user_message(
        "acme", tid, "q", store=store, ai_mode=AIMode.draft_only, invoke=fake_invoke
    )
    assert ticket.status is TicketStatus.pending_human
    msgs = await store.list_messages("acme", tid)
    ai = [m for m in msgs if m.is_ai]
    assert len(ai) == 1
    assert ai[0].body == "suggested reply"
    assert ai[0].author_sub == "ai"
    assert ai[0].author_role is Role.manager


async def test_handle_autoresolve_confident_posts_answer_and_resolves() -> None:
    store, tid = await _store_with_ticket(AIMode.autoresolve)

    async def fake_invoke(text: str) -> TicketResult:
        return _result(answer="the fix", confident=True)

    ticket = await handle_user_message(
        "acme", tid, "q", store=store, ai_mode=AIMode.autoresolve, invoke=fake_invoke
    )
    assert ticket.status is TicketStatus.resolved
    ai = [m for m in await store.list_messages("acme", tid) if m.is_ai]
    assert ai[0].body == "the fix"


async def test_handle_autoresolve_unconfident_pends() -> None:
    store, tid = await _store_with_ticket(AIMode.autoresolve)

    async def fake_invoke(text: str) -> TicketResult:
        return _result(confident=False)

    ticket = await handle_user_message(
        "acme", tid, "q", store=store, ai_mode=AIMode.autoresolve, invoke=fake_invoke
    )
    assert ticket.status is TicketStatus.pending_human


async def test_handle_missing_ticket_returns_none_no_mutation() -> None:
    store, _tid = await _store_with_ticket(AIMode.autoresolve)
    calls: list[str] = []

    async def fake_invoke(text: str) -> TicketResult:
        calls.append(text)
        return _result()

    ticket = await handle_user_message(
        "acme", "nope", "q", store=store, ai_mode=AIMode.autoresolve, invoke=fake_invoke
    )
    assert ticket is None
    assert calls == []  # never reached the graph for a missing ticket


async def test_handle_cross_tenant_ticket_is_isolated() -> None:
    store, tid = await _store_with_ticket(AIMode.autoresolve)
    store.add_tenant(Tenant(id="other", name="Other", hmac_secret="x"))

    async def fake_invoke(text: str) -> TicketResult:
        return _result()

    # 'other' cannot touch acme's ticket.
    ticket = await handle_user_message(
        "other", tid, "q", store=store, ai_mode=AIMode.autoresolve, invoke=fake_invoke
    )
    assert ticket is None
    # acme's ticket untouched (still only the initial message, still open).
    assert [m.body for m in await store.list_messages("acme", tid)] == ["initial"]
    assert (await store.get_ticket("acme", tid)).status is TicketStatus.open


def test_resolution_schema_has_no_numeric_bounds() -> None:
    # Anthropic's structured-output (output_config.format.schema) REJECTS JSON-schema
    # `minimum`/`maximum` on number types with a 400. Pydantic emits those from
    # Field(ge=/le=), so the structured Resolution model must not use them — this
    # guards against re-introducing the regression that broke every resolve call.
    import json

    schema = json.dumps(Resolution.model_json_schema())
    assert "minimum" not in schema and "maximum" not in schema
