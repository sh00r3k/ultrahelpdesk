"""PgVectorRetriever — the production RAG path over Postgres + pgvector.

Implements the same ``Retriever`` protocol as ``InMemoryRetriever`` (retriever.py)
so the resolve node (graph.py) is backend-agnostic. ``search`` embeds the query
via Ollama (nomic-embed-text, 768-dim, OpenAI-compatible /v1/embeddings) and
returns the top-k ``kb_chunk`` rows by cosine distance, scoped to ONE tenant's
``kb_namespace`` — a tenant can never retrieve another tenant's KB.

The embedder is injectable (default = ``embeddings.embed``) so tests exercise the
ranking/SQL-shaping logic with a deterministic fake and never touch Ollama or a
DB. ``search`` degrades gracefully: if embedding the query fails (Ollama
unreachable) it returns ``[]`` so the caller can fall back to a lexical retriever
rather than crash — the draft just says "insufficient context" instead of erroring.

Parameterized SQL only (``%s`` / pgvector adapter); the embedding is passed as a
``pgvector`` parameter, never string-interpolated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from ..config import settings
from .retriever import RetrievedChunk

log = logging.getLogger("ultrahelpdesk.rag.pg")

Embedder = Callable[[list[str]], list[list[float]]]


def _default_embedder(texts: list[str]) -> list[list[float]]:
    # Lazy import so importing this module never pulls in the OpenAI client (the
    # in-memory unit suite imports rag.* without ever embedding).
    from ..embeddings import embed

    return embed(texts)


@dataclass
class PgVectorRetriever:
    """Tenant-scoped pgvector retriever.

    ``conn_factory`` returns a fresh psycopg connection (autocommit, dict rows);
    ``kb_namespace`` is the namespace this retriever is bound to (one per tenant).
    ``embedder`` defaults to the real Ollama embedder but is overridable in tests.
    """

    conn_factory: Callable[[], "object"]
    tenant_id: str
    kb_namespace: str
    embedder: Embedder = _default_embedder

    def _embed_query(self, query: str) -> list[float] | None:
        try:
            vecs = self.embedder([query])
        except Exception:  # noqa: BLE001 - embeddings unreachable -> graceful fallback
            log.warning("pg_retriever: query embedding failed; returning no chunks")
            return None
        return vecs[0] if vecs else None

    def search(self, query: str, *, k: int = 4) -> list[RetrievedChunk]:
        """Top-k KB chunks for ``query`` in this tenant's namespace, by cosine.

        Returns ``[]`` (not an error) when the query cannot be embedded so the
        graph can fall back to lexical retrieval. Score is ``1 - cosine_distance``
        (higher = closer), clamped to [0, 1]."""
        if not query or not query.strip():
            return []
        vec = self._embed_query(query)
        if vec is None:
            return []
        # `<=>` is pgvector cosine distance; smaller is closer. We select the
        # distance and turn it into a [0,1] similarity score the Citation carries.
        sql = (
            "SELECT doc_id, chunk_id, text, (embedding <=> %s::vector) AS distance "
            "FROM kb_chunk WHERE tenant_id = %s AND kb_namespace = %s "
            "ORDER BY embedding <=> %s::vector ASC LIMIT %s"
        )
        param_vec = _to_pgvector(vec)
        with self.conn_factory() as conn:  # type: ignore[attr-defined]
            rows = conn.execute(
                sql, (param_vec, self.tenant_id, self.kb_namespace, param_vec, k)
            ).fetchall()
        out: list[RetrievedChunk] = []
        for r in rows:
            distance = float(r["distance"]) if r["distance"] is not None else 1.0
            score = max(0.0, min(1.0, 1.0 - distance))
            out.append(
                RetrievedChunk(
                    doc_id=r["doc_id"], chunk_id=r["chunk_id"], text=r["text"], score=score
                )
            )
        return out


def _to_pgvector(vec: list[float]) -> str:
    """Render a float vector as a pgvector literal '[a,b,c]'.

    psycopg sends it as a text param cast to ::vector in SQL — no interpolation;
    the literal is a single bound parameter, so it can't be an injection vector."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def build_pg_retriever(
    dsn: str, tenant_id: str, kb_namespace: str, *, embedder: Embedder | None = None
) -> PgVectorRetriever:
    """Construct a PgVectorRetriever bound to ``dsn`` for one tenant namespace."""
    import psycopg
    from psycopg.rows import dict_row

    def conn_factory() -> "psycopg.Connection":
        return psycopg.connect(dsn, row_factory=dict_row, autocommit=True)

    return PgVectorRetriever(
        conn_factory=conn_factory,
        tenant_id=tenant_id,
        kb_namespace=kb_namespace or tenant_id,
        embedder=embedder or _default_embedder,
    )


@dataclass
class FallbackRetriever:
    """Try the primary (pgvector) retriever; on empty/error use a backup.

    Keeps the draft_only flow grounded when pgvector is up, and degrades to the
    lexical InMemoryRetriever (or simply no chunks) when embeddings/DB are
    unreachable — so a temporary Ollama outage yields an honest "insufficient
    context" draft rather than a 500. ``primary.search`` already returns [] on an
    embedding failure, so a [] result transparently triggers the backup."""

    primary: object  # Retriever
    backup: object  # Retriever

    def search(self, query: str, *, k: int = 4) -> list[RetrievedChunk]:
        try:
            hits = self.primary.search(query, k=k)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - never let retrieval crash the graph
            log.warning("pg_retriever: primary search failed; using backup")
            hits = []
        if hits:
            return hits
        try:
            return self.backup.search(query, k=k)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            return []


def tenant_retriever(tenant_id: str, kb_namespace: str):
    """The retriever for a tenant's resolve/draft pass, per settings.use_pgvector.

    Prod (use_pgvector=true): a tenant-scoped PgVectorRetriever over the helpdesk
    DB, wrapped in a FallbackRetriever so an embeddings/DB blip degrades to "no
    chunks" (honest insufficient-context draft) rather than a crash. Tests/dev
    (default false): a bare InMemoryRetriever — zero infra, no DB, no network.
    This is the seam wiring the resolve node to the KB (Plan 5 §1.3)."""
    from .retriever import InMemoryRetriever

    if not settings.use_pgvector:
        return InMemoryRetriever()
    pg = build_pg_retriever(settings.database_url, tenant_id, kb_namespace or tenant_id)
    return FallbackRetriever(primary=pg, backup=InMemoryRetriever())
