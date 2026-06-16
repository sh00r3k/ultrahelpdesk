"""Embeddings via Ollama nomic-embed-text over the OpenAI-compatible /v1.

Used by the insights clustering pass. Isolated behind a tiny `embed` function +
an injectable protocol so tests pass a fake embedder (deterministic vectors) and
never touch the network. nomic-embed-text is 768-dim; the helpdesk DB has pgvector
enabled, but clustering here is done in-process (numpy-free cosine) so it works
identically with the in-memory store.
"""

from __future__ import annotations

import logging
from typing import Protocol

from openai import OpenAI

from .config import settings

log = logging.getLogger("ultrahelpdesk.embeddings")

OLLAMA_BASE_URL = "http://host.docker.internal:11434/v1"
EMBED_MODEL = "nomic-embed-text"

_client: OpenAI | None = None


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


def _ollama_client() -> OpenAI:
    global _client
    if _client is None:
        base = getattr(settings, "embeddings_base_url", "") or OLLAMA_BASE_URL
        _client = OpenAI(base_url=base, api_key="ollama")
    return _client


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with nomic-embed-text. Raises on transport error;
    callers (insights) catch and fall back to non-embedding clustering."""
    if not texts:
        return []
    resp = _ollama_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
