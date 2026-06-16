"""KB chunking, ingest idempotency, and PgVectorRetriever ranking.

All offline: a deterministic FAKE embedder stands in for Ollama and a fake
psycopg connection stands in for Postgres, so we exercise the chunk→embed→upsert
pipeline and the cosine-ranking SQL shaping with zero infra.
"""

from __future__ import annotations

import math

from ultrahelpdesk.kb_ingest import ingest_entries
from ultrahelpdesk.rag import PgVectorRetriever, doc_to_chunks, faq_to_chunks
from ultrahelpdesk.rag.pg_retriever import FallbackRetriever, _to_pgvector
from ultrahelpdesk.rag.retriever import InMemoryRetriever
from ultrahelpdesk.store import InMemoryStore

# --- deterministic fake embedder ------------------------------------------
# A 3-dim bag-of-words-ish vector keyed on a few marker tokens so cosine
# similarity is predictable and we can assert ranking without a real model.
_AXES = ["password", "billing", "api"]


async def fake_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for t in texts:
        low = t.lower()
        vec = [float(low.count(ax)) for ax in _AXES]
        # avoid all-zero (cosine undefined); add a tiny uniform component
        vec = [v + 0.01 for v in vec]
        out.append(vec)
    return out


# --- chunking -------------------------------------------------------------


def test_faq_to_chunks_one_per_entry():
    chunks = faq_to_chunks(
        [
            {"question": "How do I reset my password?", "answer": "Use settings.", "tags": ["a"]},
            {"doc_id": "billing-1", "question": "Billing?", "answer": "Monthly."},
        ]
    )
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "0"
    assert "Q:" in chunks[0].text and "A:" in chunks[0].text
    assert chunks[1].doc_id == "billing-1"  # explicit doc_id honoured


def test_doc_to_chunks_splits_paragraphs_and_coalesces():
    text = "Para one is long enough to stand on its own as a chunk here.\n\nshort\n\nAnother long paragraph that comfortably exceeds the minimum chunk size threshold."
    chunks = doc_to_chunks("d1", text, min_chars=40)
    assert len(chunks) >= 2
    assert all(c.doc_id == "d1" for c in chunks)
    assert [c.chunk_id for c in chunks] == [str(i) for i in range(len(chunks))]


def test_faq_skips_empty_entries():
    assert faq_to_chunks([{"tags": ["x"]}, {"question": "", "answer": ""}]) == []


# --- ingest idempotency ---------------------------------------------------


async def test_ingest_upserts_and_is_idempotent():
    store = InMemoryStore()
    entries = [
        {"doc_id": "kb1", "question": "Reset password?", "answer": "Settings page."},
        {"doc_id": "kb2", "question": "Billing cycle?", "answer": "Monthly billing."},
    ]
    r1 = await ingest_entries(store, "acme", "acme", entries, embedder=fake_embed)
    assert r1 == {"docs": 2, "chunks": 2, "upserted": 2}
    assert await store.kb_chunk_count() == 2
    # Re-ingest the SAME docs -> overwrite, not duplicate.
    r2 = await ingest_entries(store, "acme", "acme", entries, embedder=fake_embed)
    assert r2["upserted"] == 2
    assert await store.kb_chunk_count() == 2  # still 2, idempotent on the chunk key
    assert await store.kb_stats("acme") == {"acme": 2}


async def test_ingest_namespace_isolation():
    store = InMemoryStore()
    await ingest_entries(
        store,
        "acme",
        "acme",
        [{"doc_id": "d", "text": "alpha beta gamma delta epsilon"}],
        embedder=fake_embed,
    )
    await ingest_entries(
        store,
        "demo",
        "demo",
        [{"doc_id": "d", "text": "alpha beta gamma delta epsilon"}],
        embedder=fake_embed,
    )
    # Same doc_id, different (tenant, namespace) -> distinct rows.
    assert await store.kb_chunk_count() == 2
    assert await store.kb_stats("acme") == {"acme": 1}
    assert await store.kb_stats() == {"demo": 1, "acme": 1}


async def test_ingest_empty_returns_zeros():
    store = InMemoryStore()
    assert await ingest_entries(store, "t", "t", [], embedder=fake_embed) == {
        "docs": 0,
        "chunks": 0,
        "upserted": 0,
    }


# --- PgVectorRetriever ranking (fake DB) ----------------------------------


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return self._rows


class _FakeConn:
    """Stand-in async psycopg conn: ranks an in-memory corpus by cosine to the
    query vector, exactly as the real `embedding <=> %s` ORDER BY would, so we
    test the retriever's param-shaping + score mapping without Postgres."""

    def __init__(self, corpus, embedder, recorder):
        self.corpus = corpus  # list[(doc_id, chunk_id, text)]
        self.embedder = embedder
        self.recorder = recorder
        self.row_factory = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return None

    async def execute(self, sql, params):
        self.recorder["last_sql"], self.recorder["last_params"] = sql, params
        # params: (vec_literal, tenant, ns, vec_literal, k)
        qvec = _parse_literal(params[0])
        k = params[-1]
        scored = []
        for doc_id, chunk_id, text in self.corpus:
            dvec = (await self.embedder([text]))[0]
            dist = 1.0 - _cosine(qvec, dvec)
            scored.append({"doc_id": doc_id, "chunk_id": chunk_id, "text": text, "distance": dist})
        scored.sort(key=lambda r: r["distance"])
        return _FakeCursor(scored[:k])


class _FakePool:
    """Minimal AsyncConnectionPool stand-in: .connection() yields one fake conn."""

    def __init__(self, conn):
        self._conn = conn

    def connection(self):
        return self._conn


class _BoomPool:
    """A pool whose .connection() raises on entry — simulates DB down."""

    def connection(self):
        class _Ctx:
            async def __aenter__(self):
                raise RuntimeError("db down")

            async def __aexit__(self, *a):
                return None

        return _Ctx()


def _parse_literal(lit: str) -> list[float]:
    return [float(x) for x in lit.strip("[]").split(",")]


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def test_pgvector_ranks_by_cosine_scoped_to_namespace():
    corpus = [
        ("pw", "0", "Reset your password from account settings"),
        ("bill", "0", "Our billing cycle runs monthly"),
        ("api", "0", "Create an api key in the dashboard"),
    ]
    rec: dict = {}
    conn = _FakeConn(corpus, fake_embed, rec)
    r = PgVectorRetriever(
        pool=_FakePool(conn), tenant_id="acme", kb_namespace="acme", embedder=fake_embed
    )
    hits = await r.search("how do I reset my password", k=2)
    assert hits and hits[0].doc_id == "pw"
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    # tenant + namespace are bound into the parameterized SQL (no interpolation).
    assert "%s::vector" in rec["last_sql"]
    assert rec["last_params"][1] == "acme" and rec["last_params"][2] == "acme"


async def test_pgvector_empty_query_returns_empty():
    conn = _FakeConn([], fake_embed, {})
    r = PgVectorRetriever(
        pool=_FakePool(conn), tenant_id="t", kb_namespace="t", embedder=fake_embed
    )
    assert await r.search("   ") == []


async def test_pgvector_graceful_fallback_when_embedding_fails():
    async def boom(texts):
        raise RuntimeError("ollama down")

    conn = _FakeConn([("d", "0", "x")], boom, {})
    r = PgVectorRetriever(pool=_FakePool(conn), tenant_id="t", kb_namespace="t", embedder=boom)
    # Embedding failure -> [] (caller can fall back), never raises.
    assert await r.search("anything") == []


async def test_fallback_retriever_uses_backup_when_primary_empty():
    backup = InMemoryRetriever()
    backup.add("d1", "0", "Reset your password from settings")
    primary_empty = PgVectorRetriever(
        pool=_BoomPool(),
        tenant_id="t",
        kb_namespace="t",
        embedder=fake_embed,
    )
    fr = FallbackRetriever(primary=primary_empty, backup=backup)
    hits = await fr.search("reset password", k=2)
    assert hits and hits[0].doc_id == "d1"


def test_to_pgvector_literal_shape():
    assert _to_pgvector([1.0, 2.5, 0.0]) == "[1.0,2.5,0.0]"
