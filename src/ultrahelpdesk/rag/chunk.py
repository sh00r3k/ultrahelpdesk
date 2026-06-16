"""KB chunking: turn FAQ entries and free-form docs into embeddable chunks.

The KB ingest pipeline supports two source shapes (Plan 5 §1.4):

- FAQ entries — ``{question, answer, tags}``. Each becomes ONE chunk whose text
  is ``Q: <question>\nA: <answer>`` (so the embedding captures both the user's
  phrasing and the canonical answer). chunk_id is ``"0"`` — a FAQ entry is one
  atomic unit, never split.
- Plain docs / markdown — chunked by blank-line-separated paragraphs, with tiny
  adjacent paragraphs coalesced so a chunk carries enough signal to embed well.

A ``KbChunk`` is the storage unit: (doc_id, chunk_id, text, tags). The doc_id is
the idempotency key together with chunk_id — re-ingesting the same doc_id
overwrites its chunks rather than duplicating them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class KbChunk:
    """One embeddable unit of KB text, addressed by (doc_id, chunk_id)."""

    doc_id: str
    chunk_id: str
    text: str
    tags: list[str] = field(default_factory=list)


def _slug(text: str, fallback: str) -> str:
    """A stable, human-readable doc_id from a question/title, else a fallback."""
    s = re.sub(r"[^a-z0-9а-я]+", "-", text.strip().lower()).strip("-")
    return s[:64] or fallback


def faq_to_chunks(entries: list[dict]) -> list[KbChunk]:
    """Map FAQ ``{doc_id?, question, answer, tags?}`` entries to single chunks.

    ``doc_id`` is honoured when supplied (so a host can keep stable ids for
    idempotent re-ingest); otherwise it is derived from the question slug. An
    entry with neither question nor answer is skipped.
    """
    chunks: list[KbChunk] = []
    for e in entries:
        question = (e.get("question") or "").strip()
        answer = (e.get("answer") or "").strip()
        text = (e.get("text") or "").strip()
        if not (question or answer or text):
            continue
        if text and not (question or answer):
            # A doc-shaped entry slipped into the FAQ list — paragraph-chunk it.
            doc_id = e.get("doc_id") or _slug(text.splitlines()[0], uuid4().hex)
            chunks.extend(doc_to_chunks(doc_id, text, tags=e.get("tags") or []))
            continue
        body = f"Q: {question}\nA: {answer}".strip()
        doc_id = e.get("doc_id") or _slug(question or answer, uuid4().hex)
        chunks.append(KbChunk(doc_id=doc_id, chunk_id="0", text=body, tags=e.get("tags") or []))
    return chunks


def doc_to_chunks(
    doc_id: str, text: str, *, tags: list[str] | None = None, min_chars: int = 120
) -> list[KbChunk]:
    """Chunk a plain/markdown doc by paragraphs, coalescing tiny ones.

    Paragraphs are split on blank lines; consecutive short paragraphs are merged
    until a chunk reaches ``min_chars`` so we never embed a one-line fragment.
    chunk_id is the ordinal index as a string ("0", "1", ...).
    """
    tags = tags or []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[KbChunk] = []
    buf = ""
    for p in paragraphs:
        buf = f"{buf}\n\n{p}".strip() if buf else p
        if len(buf) >= min_chars:
            chunks.append(KbChunk(doc_id=doc_id, chunk_id=str(len(chunks)), text=buf, tags=tags))
            buf = ""
    if buf:
        chunks.append(KbChunk(doc_id=doc_id, chunk_id=str(len(chunks)), text=buf, tags=tags))
    return chunks
