"""resolve_node grounding: drafts cite the chunks actually retrieved, carrying
real retrieval scores, and the draft_only invariant is preserved end to end.

The LLM is faked (monkeypatch graph.parse_structured) so no key/network; we drive
the real resolve_node + _ground_citations and assert citations are grounded in
retrieval, not in whatever the model asserts.
"""

from __future__ import annotations

from ultrahelpdesk import graph
from ultrahelpdesk.config import AIMode
from ultrahelpdesk.orchestrator import decide
from ultrahelpdesk.rag.retriever import RetrievedChunk
from ultrahelpdesk.schemas import (
    Category,
    Citation,
    Classification,
    CostRecord,
    Resolution,
    TicketResult,
    TicketStatus,
    Urgency,
)


def _fake_cost(node: str) -> CostRecord:
    return CostRecord(node=node, model_id="m", input_tokens=1, output_tokens=1, cost_usd=0.0)


async def test_resolve_node_grounds_citations_to_retrieved_chunks(monkeypatch):
    chunks = [
        RetrievedChunk("pw", "0", "Reset your password from account settings", score=0.91),
        RetrievedChunk("bill", "0", "Billing runs monthly", score=0.40),
    ]

    async def fake_parse(**kwargs):
        # model cites the password chunk by its [doc#chunk] id, with a BOGUS score
        return (
            Resolution(
                answer="Go to settings to reset.",
                citations=[Citation(doc_id="pw", chunk_id="pw#0", score=0.1)],
                confident=True,
            ),
            _fake_cost("resolve"),
        )

    monkeypatch.setattr(graph, "parse_structured", fake_parse)
    out = await graph.resolve_node({"text": "reset password", "chunks": chunks})
    res = out["resolution"]
    # Grounded: only the cited chunk, and its REAL retrieval score (0.91), not 0.1.
    assert len(res.citations) == 1
    assert res.citations[0].doc_id == "pw"
    assert res.citations[0].score == 0.91


async def test_resolve_node_insufficient_context_is_unconfident(monkeypatch):
    async def fake_parse(**kwargs):
        return (
            Resolution(answer="I don't have enough info.", citations=[], confident=False),
            _fake_cost("resolve"),
        )

    monkeypatch.setattr(graph, "parse_structured", fake_parse)
    out = await graph.resolve_node({"text": "obscure question", "chunks": []})
    assert out["resolution"].confident is False


def test_ground_citations_falls_back_when_no_match():
    chunks = [RetrievedChunk("a", "0", "text", score=0.5)]
    model_cits = [Citation(doc_id="unrelated", chunk_id="z#9", score=0.3)]
    grounded = graph._ground_citations(chunks, model_cits)
    # No retrieved chunk matched -> keep the model's own citations (never drop).
    assert grounded == model_cits


def test_draft_only_never_resolves_even_when_confident():
    """The grounded, confident resolution must still go to pending_human in
    draft_only — the operator sends, the helpdesk never auto-answers a user."""
    result = TicketResult(
        ticket_id="t",
        classification=Classification(
            category=Category.how_to, urgency=Urgency.low, language="en", needs_human=False
        ),
        resolution=Resolution(
            answer="Grounded answer",
            citations=[Citation(doc_id="pw", chunk_id="0", score=0.9)],
            confident=True,
        ),
    )
    d = decide(AIMode.draft_only, result)
    assert d.new_status is TicketStatus.pending_human
    assert d.post_ai_message is True  # saved as a DRAFT, not sent
    assert d.escalated is False
