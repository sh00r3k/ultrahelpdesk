"""Retrieval-augmented generation: ingest docs, embed, search.

The thin slice ships an in-memory keyword retriever so the graph runs with zero
infra; `PgVectorRetriever` is the production path (Postgres + pgvector + Ollama
embeddings) named in the README and ADR-0002. Both satisfy the same `Retriever`
protocol, so the resolve node never knows which backend it's talking to.
"""

from .chunk import KbChunk, doc_to_chunks, faq_to_chunks
from .pg_retriever import PgVectorRetriever, build_pg_retriever
from .retriever import InMemoryRetriever, RetrievedChunk, Retriever

__all__ = [
    "Retriever",
    "RetrievedChunk",
    "InMemoryRetriever",
    "PgVectorRetriever",
    "build_pg_retriever",
    "KbChunk",
    "faq_to_chunks",
    "doc_to_chunks",
]
