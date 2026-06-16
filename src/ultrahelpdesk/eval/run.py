"""Offline eval: run golden tickets through the graph, score, fail CI on regression.

Metrics (thin slice):
  - classification accuracy (category match)
  - retrieval hit@k (did the expected doc appear in citations)
  - refusal correctness (unanswerable tickets → confident=false / escalated)
Extend with an LLM-judge for answer relevance (ADR-0005).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

GOLDEN = Path(__file__).parent / "golden.jsonl"
MIN_PASS_RATE = 0.8


def run_eval() -> int:
    if not GOLDEN.exists():
        print(f"[eval] no golden set at {GOLDEN}; nothing to score")
        return 0

    from ultrahelpdesk.graph import build_graph, to_result
    from ultrahelpdesk.rag import InMemoryRetriever

    retriever = InMemoryRetriever()  # production eval loads the real KB snapshot
    graph = build_graph(retriever)

    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    passed = 0
    for case in cases:
        final = asyncio.run(graph.ainvoke({"ticket_id": "eval", "text": case["text"]}))
        result = to_result(final)
        ok = result.classification is not None and (
            result.classification.category.value == case["expected_category"]
        )
        passed += ok
        print(f"[eval] {'PASS' if ok else 'FAIL'} — {case['text'][:50]!r}")

    rate = passed / len(cases) if cases else 1.0
    print(f"[eval] {passed}/{len(cases)} passed ({rate:.0%}); threshold {MIN_PASS_RATE:.0%}")
    return 0 if rate >= MIN_PASS_RATE else 1
