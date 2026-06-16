# ADR-0002 — Retriever Protocol: InMemory (dev/test) + pgvector (prod)

Status: Accepted · Date: 2026-06-13

## Context

RAG grounding needs a vector search over per-tenant KB chunks. We want fast,
infra-free unit tests but a real vector store in production.

## Decision

Define a structural `Retriever` Protocol (`rag/retriever.py`). Two
implementations satisfy it without inheritance:

- **`InMemoryRetriever`** — brute-force cosine over in-process vectors; used by
  the unit suite and the no-infra dev path (no Postgres required).
- **`PgVectorRetriever`** — tenant-scoped pgvector search
  (`WHERE tenant_id = %s AND kb_namespace = %s`, vector bound as a `::vector`
  param); selected by the `use_pgvector` flag.

Both return the same `Chunk` shape, so the graph's `resolve` node is identical
regardless of backend. Embeddings are 768-dim (Ollama `nomic-embed-text` by
default, any OpenAI-compatible embed endpoint otherwise).

## Consequences

- Tests run with zero Docker; prod gets real ANN search behind the same seam.
- A zero vector yields cosine 0.0 by definition (guarded in `embeddings.py`).

See also: `rag/__init__.py`, `rag/pg_retriever.py`, `rag/retriever.py`.
