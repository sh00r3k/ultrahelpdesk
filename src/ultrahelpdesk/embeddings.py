"""Embeddings via Ollama nomic-embed-text over the OpenAI-compatible /v1.

Used by the insights clustering pass. Isolated behind a tiny async `embed`
function + an injectable protocol so tests pass a fake embedder (deterministic
vectors) and never touch the network. nomic-embed-text is 768-dim; the helpdesk
DB has pgvector enabled, but clustering here is done in-process (numpy-free
cosine) so it works identically with the in-memory store.

`embed` delegates to the shared async agentkit ``LLMClient`` (the same client the
structured LLM calls use), whose ``embed_texts`` is wired to embed_base_url/
embed_model from the EMBEDDINGS_*-aliased Settings fields.
"""

from __future__ import annotations

from typing import Awaitable, Callable, Protocol, cast

from agentkit import get_logger

log = get_logger("ultrahelpdesk.embeddings")


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> Awaitable[list[list[float]]]: ...


EmbedderFn = Callable[[list[str]], Awaitable[list[list[float]]]]


async def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with nomic-embed-text. Raises on transport error;
    callers (insights) catch and fall back to non-embedding clustering."""
    if not texts:
        return []
    from .llm import client

    # agentkit ships no py.typed, so embed_texts() is seen as untyped (-> Any).
    return cast("list[list[float]]", await client().embed_texts(texts))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na: float = sum(x * x for x in a) ** 0.5
    nb: float = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
