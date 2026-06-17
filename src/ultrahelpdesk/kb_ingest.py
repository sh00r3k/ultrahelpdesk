"""KB ingest pipeline: chunk → embed → upsert into kb_chunk (Plan 5 §1.4).

Two entry shapes per request (mirrors the FAQ seed + free-form docs):

- FAQ entries: ``{doc_id?, question, answer, tags?}`` — one chunk each.
- Plain docs:  ``{doc_id, text, tags?}`` — chunked by paragraph.

Embedding is injectable (default = Ollama nomic-embed-text) so tests run with a
deterministic fake embedder and never touch the network; the DB upsert is via the
PgStore method (idempotent on the chunk key). The pipeline is LLM-free and never
posts anything to a user — it only populates the retrieval corpus.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from agentkit import get_logger

from .rag.chunk import KbChunk, faq_to_chunks
from .store import Store

log = get_logger("ultrahelpdesk.kb_ingest")

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


async def _default_embedder(texts: list[str]) -> list[list[float]]:
    from .embeddings import embed

    return await embed(texts)


def chunk_entries(entries: list[dict[str, Any]]) -> list[KbChunk]:
    """Turn a mixed list of FAQ/doc entries into KbChunks (see rag.chunk)."""
    return faq_to_chunks(entries)


async def ingest_entries(
    store: Store,
    tenant: str,
    kb_namespace: str,
    entries: list[dict[str, Any]],
    *,
    embedder: Embedder | None = None,
) -> dict[str, int]:
    """Chunk + embed + upsert ``entries`` for ``tenant``/``kb_namespace``.

    Returns ``{docs, chunks, upserted}``. Embedding is batched (one Ollama call
    for the whole request). The store upsert is idempotent on the chunk key, so
    re-ingesting the same doc_ids overwrites rather than duplicates."""
    embed_fn = embedder or _default_embedder
    chunks = chunk_entries(entries)
    if not chunks:
        return {"docs": 0, "chunks": 0, "upserted": 0}
    vectors = await embed_fn([c.text for c in chunks])
    if len(vectors) != len(chunks):
        raise ValueError(f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks")
    rows = [(c.doc_id, c.chunk_id, c.text, vec) for c, vec in zip(chunks, vectors)]
    upserted = await store.upsert_kb_chunks(tenant, kb_namespace, rows)
    docs = len({c.doc_id for c in chunks})
    log.info(
        "kb_ingest.upserted",
        tenant=tenant,
        kb_namespace=kb_namespace,
        docs=docs,
        chunks=len(chunks),
        upserted=upserted,
    )
    return {"docs": docs, "chunks": len(chunks), "upserted": upserted}
