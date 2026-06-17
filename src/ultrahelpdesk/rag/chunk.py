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
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

# Invisible / direction-control code points an attacker can hide instructions in
# (zero-width joiners/spaces, BOM, bidi overrides, LRM/RLM). Stripped before any
# KB text is embedded/stored (SEC-10) or fed to an LLM (SEC-11), so hidden-
# character payloads cannot survive ingest into the retrievable corpus.
_ZERO_WIDTH_BIDI = (
    "​‌‍‎‏"  # ZWSP, ZWNJ, ZWJ, LRM, RLM
    "‪‫‬‭‮"  # bidi embeddings/overrides
    "⁦⁧⁨⁩"  # bidi isolates
    "⁠﻿"  # word-joiner, BOM/ZWNBSP
)
_ZERO_WIDTH_BIDI_RE = re.compile(f"[{re.escape(_ZERO_WIDTH_BIDI)}]")

# C0 (except \t \n \r) and C1 control characters — never legitimate in KB text.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def sanitize_untrusted(text: str) -> str:
    """NFKC-normalize and strip zero-width/bidi + C0/C1 control characters.

    Applied to all untrusted text (KB chunks at ingest, backfilled ticket bodies
    before they reach an LLM) so invisible-character instruction smuggling cannot
    survive into the embedded corpus or a prompt. Tab/newline/CR are preserved;
    everything else in the control ranges is dropped. Pure, idempotent."""
    if not text:
        return text
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_BIDI_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    return text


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


def faq_to_chunks(entries: list[dict[str, Any]]) -> list[KbChunk]:
    """Map FAQ ``{doc_id?, question, answer, tags?}`` entries to single chunks.

    ``doc_id`` is honoured when supplied (so a host can keep stable ids for
    idempotent re-ingest); otherwise it is derived from the question slug. An
    entry with neither question nor answer is skipped.
    """
    chunks: list[KbChunk] = []
    for e in entries:
        # SEC-10: strip invisible/control chars + NFKC-normalize before the text
        # is slugged, embedded, or stored, so hidden-character instructions cannot
        # survive ingest into the retrievable corpus.
        question = sanitize_untrusted((e.get("question") or "").strip())
        answer = sanitize_untrusted((e.get("answer") or "").strip())
        text = sanitize_untrusted((e.get("text") or "").strip())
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
    # SEC-10: normalize + strip invisible/control chars before chunking/storing.
    text = sanitize_untrusted(text)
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
