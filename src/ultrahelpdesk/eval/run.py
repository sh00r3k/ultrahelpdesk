"""Offline eval gate (UHD-T09): retrieval quality over a golden set, no LLM.

The per-PR CI gate must be deterministic and creds-free, so it scores the
RETRIEVAL stage only — the part that gates answer quality without a model call:

  - recall@k  — does the expected KB doc appear in the top-k retrieved chunks?
  - MRR       — mean reciprocal rank of the expected doc (rank quality, not just hit)

The gate is recall@k over the ANSWERABLE cases. Refusal correctness on
out-of-domain ("unanswerable") cases is a resolve-node (LLM) concern — the
heuristic retriever can't reliably refuse by score alone — so it is asserted in
the unit suite (test_resolve_grounding) and only REPORTED here, not gated.

LLM-judge metrics (faithfulness / answer relevance) are a separate NIGHTLY job
(ADR-0005) — they need a model and are not a per-PR gate.

golden.jsonl holds two record kinds:
  {"kind": "doc",  "doc_id", "chunk_id", "text"}                    — seed the KB
  {"kind": "case", "text", "expected_doc", "unanswerable", ...}     — a query case
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

GOLDEN = Path(__file__).parent / "golden.jsonl"
TOP_K = 4
MIN_PASS_RATE = 0.8


def _load() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    docs = [r for r in records if r.get("kind") == "doc"]
    cases = [r for r in records if r.get("kind") == "case"]
    return docs, cases


async def _score(
    docs: list[dict[str, Any]], cases: list[dict[str, Any]]
) -> tuple[int, int, float, list[str]]:
    """Return (hits, answerable_total, mrr, report_lines) over answerable cases."""
    from ultrahelpdesk.rag import InMemoryRetriever

    retriever = InMemoryRetriever()
    for d in docs:
        retriever.add(d["doc_id"], d["chunk_id"], d["text"])

    hits = 0
    rr_sum = 0.0
    answerable = 0
    lines: list[str] = []
    for case in cases:
        if case.get("unanswerable"):
            lines.append(f"  [skip] refusal-case (asserted in unit suite)  {case['text'][:42]!r}")
            continue
        answerable += 1
        ids = [h.doc_id for h in await retriever.search(case["text"], k=TOP_K)]
        want = case["expected_doc"]
        rank = ids.index(want) + 1 if want in ids else 0
        rr_sum += (1.0 / rank) if rank else 0.0
        hits += rank != 0
        lines.append(
            f"  [{'PASS' if rank else 'FAIL'}] recall@{TOP_K} rank={rank or '-'}  {case['text'][:42]!r}"
        )
    mrr = rr_sum / answerable if answerable else 1.0
    return hits, answerable, mrr, lines


def run_eval() -> int:
    if not GOLDEN.exists():
        print(f"[eval] no golden set at {GOLDEN}; nothing to score")
        return 0

    docs, cases = _load()
    if not cases:
        print("[eval] golden set has no cases; nothing to score")
        return 0

    hits, total, mrr, lines = asyncio.run(_score(docs, cases))
    print("\n".join(lines))
    rate = hits / total if total else 1.0
    print(
        f"[eval] recall@{TOP_K} {hits}/{total} ({rate:.0%})  MRR={mrr:.2f}  "
        f"threshold={MIN_PASS_RATE:.0%}"
    )
    return 0 if rate >= MIN_PASS_RATE else 1
