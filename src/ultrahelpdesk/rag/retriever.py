"""Retriever protocol + a zero-infra in-memory implementation.

`PgVectorRetriever` will implement the same protocol against Postgres/pgvector
with embedding similarity; the in-memory version uses naive token overlap so the
end-to-end graph is runnable and testable without a database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    text: str
    score: float


class Retriever(Protocol):
    async def search(self, query: str, *, k: int = 4) -> list[RetrievedChunk]: ...


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-zа-я0-9]+", s.lower()))


@dataclass
class InMemoryRetriever:
    """Naive lexical-overlap retriever. Good enough to wire + test the graph."""

    chunks: list[RetrievedChunk] = field(default_factory=list)

    def add(self, doc_id: str, chunk_id: str, text: str) -> None:
        self.chunks.append(RetrievedChunk(doc_id, chunk_id, text, score=0.0))

    async def search(self, query: str, *, k: int = 4) -> list[RetrievedChunk]:
        q = _tokens(query)
        if not q:
            return []
        scored: list[RetrievedChunk] = []
        for c in self.chunks:
            overlap = len(q & _tokens(c.text))
            if overlap:
                scored.append(RetrievedChunk(c.doc_id, c.chunk_id, c.text, overlap / len(q)))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:k]
