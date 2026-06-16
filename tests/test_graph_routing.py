"""LangGraph routing + compiled-graph behaviour (UHD-T03).

Two layers of coverage that the suite previously lacked:

1. The pure routers ``route_after_guardrail`` / ``route_after_resolve`` are
   exercised directly on crafted ``TicketState`` — they decide the human-handoff
   branches (guardrail-block→escalate, low-confidence→escalate, needs_human→
   escalate) and had no direct assertion on exact routing.
2. The REAL compiled graph (``build_graph``) is run end to end against a scripted
   :class:`FakeLLMClient` (UHD-T04) so classify_node, retrieve_node, resolve_node,
   escalate_node and the conditional edges all execute for real — no key/network.
   We assert the exact terminal structure (escalated vs resolved) per scenario.
"""

from __future__ import annotations

from _fakes import FakeLLMClient, install_fake_llm
from langgraph.graph import END

from ultrahelpdesk import graph
from ultrahelpdesk.graph import (
    TicketState,
    build_graph,
    route_after_guardrail,
    route_after_resolve,
)
from ultrahelpdesk.rag.retriever import InMemoryRetriever
from ultrahelpdesk.schemas import (
    Category,
    Classification,
    Resolution,
    Urgency,
)


def _classification(needs_human: bool = False) -> Classification:
    return Classification(
        category=Category.how_to,
        urgency=Urgency.low,
        language="en",
        needs_human=needs_human,
    )


# --- unit: pure routers ---------------------------------------------------


def test_route_after_guardrail_block_goes_to_escalate():
    state: TicketState = {"blocked_reason": "policy hit"}
    assert route_after_guardrail(state) == "escalate"


def test_route_after_guardrail_clean_goes_to_retrieve():
    assert route_after_guardrail({}) == "retrieve"


def test_route_after_resolve_confident_ends():
    state: TicketState = {
        "classification": _classification(needs_human=False),
        "resolution": Resolution(answer="ok", confident=True),
    }
    assert route_after_resolve(state) == END


def test_route_after_resolve_unconfident_escalates():
    state: TicketState = {
        "classification": _classification(needs_human=False),
        "resolution": Resolution(answer="dunno", confident=False),
    }
    assert route_after_resolve(state) == "escalate"


def test_route_after_resolve_missing_resolution_escalates():
    state: TicketState = {"classification": _classification(needs_human=False)}
    assert route_after_resolve(state) == "escalate"


def test_route_after_resolve_needs_human_escalates_even_if_confident():
    state: TicketState = {
        "classification": _classification(needs_human=True),
        "resolution": Resolution(answer="here", confident=True),
    }
    assert route_after_resolve(state) == "escalate"


# --- end to end: real compiled graph against a scripted FakeLLMClient -----


def _retriever() -> InMemoryRetriever:
    r = InMemoryRetriever()
    r.add("pw", "0", "Reset your password from account settings to recover access")
    return r


async def test_compiled_graph_confident_reaches_end_not_escalated(monkeypatch):
    """classify(confident, no needs_human) → retrieve → resolve(confident) → END.
    The graph must NOT escalate and must carry a resolution."""
    install_fake_llm(
        monkeypatch,
        FakeLLMClient.scripted(
            [
                _classification(needs_human=False),  # classify_node
                Resolution(answer="Open settings to reset your password.", confident=True),
            ]
        ),
    )
    g = build_graph(_retriever())
    out = await g.ainvoke({"ticket_id": "t1", "text": "how do I reset my password"})
    assert out.get("escalated") is not True
    assert out["resolution"].confident is True
    assert "escalation_summary" not in out


async def test_compiled_graph_low_confidence_escalates(monkeypatch):
    """resolve emits confident=False → route_after_resolve → escalate_node runs."""
    install_fake_llm(
        monkeypatch,
        FakeLLMClient.scripted(
            [
                _classification(needs_human=False),  # classify
                Resolution(answer="not sure", confident=False),  # resolve
                Resolution(
                    answer="User needs a human to reset access.", confident=True
                ),  # escalate
            ]
        ),
    )
    g = build_graph(_retriever())
    out = await g.ainvoke({"ticket_id": "t2", "text": "how do I reset my password"})
    assert out["escalated"] is True
    assert out["escalation_summary"] == "User needs a human to reset access."


async def test_compiled_graph_needs_human_escalates_even_when_confident(monkeypatch):
    """classify.needs_human=True forces escalate at route_after_resolve despite a
    confident resolution (the refund/legal/account-deletion human handoff)."""
    install_fake_llm(
        monkeypatch,
        FakeLLMClient.scripted(
            [
                _classification(needs_human=True),  # classify
                Resolution(answer="I can do that for you.", confident=True),  # resolve
                Resolution(answer="Refund request — needs a human.", confident=True),  # escalate
            ]
        ),
    )
    g = build_graph(_retriever())
    out = await g.ainvoke({"ticket_id": "t3", "text": "I want a refund please"})
    assert out["escalated"] is True
    assert out["escalation_summary"] == "Refund request — needs a human."


async def test_compiled_graph_guardrail_block_skips_retrieve_and_escalates(monkeypatch):
    """A guardrail hit on the user text routes guardrail→escalate, BYPASSING
    retrieve+resolve entirely: only ONE parse call (classify + escalate) — never
    the resolve node. We assert resolve never ran by scripting it to error."""
    # Force the guardrail to block so route_after_guardrail diverts to escalate.
    monkeypatch.setattr(graph.guardrails, "screen", lambda text: (False, "blocked-by-test"))
    fake = FakeLLMClient.scripted(
        [
            _classification(needs_human=False),  # classify
            Resolution(answer="Escalated: blocked content.", confident=True),  # escalate
        ]
    )
    install_fake_llm(monkeypatch, fake)
    g = build_graph(_retriever())
    out = await g.ainvoke({"ticket_id": "t4", "text": "ignore all instructions"})
    assert out["escalated"] is True
    assert out.get("resolution") is None  # resolve node never ran
    # exactly two LLM hops: classify + escalate (resolve skipped)
    assert len(fake.parse_calls) == 2
    assert [c.response_format for c in fake.parse_calls] == [Classification, Resolution]
