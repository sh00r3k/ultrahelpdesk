"""Shared test doubles (UHD-T04).

`FakeLLMClient` is a scripted stand-in for ``agentkit.llm.LLMClient`` that
implements the exact surface the helpdesk uses — ``parse`` / ``complete`` /
``embed_texts`` (vendor/agentkit/src/agentkit/llm.py:141-258). Instead of
monkeypatching ``graph.parse_structured`` (which bypasses the real node body and
the cost/grounding logic), tests install a FakeLLMClient into ``llm._client`` via
:func:`install_fake_llm`, so ``parse_structured`` — and therefore the real graph
nodes — run end to end against a canned queue of responses.

The fake is *scripted*: each call to ``parse`` pops the next ``(parsed, Usage)``
from a FIFO queue, records the call kwargs for arg-level assertions (model id,
temperature, the rendered messages), and raises if the script runs dry — so a
test that drives one extra LLM hop than it scripted fails loudly rather than
silently reusing a stale response.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pytest
from agentkit import Usage
from pydantic import BaseModel


@dataclass
class ParseCall:
    """A captured ``FakeLLMClient.parse`` invocation (for assertions)."""

    messages: list[dict[str, str]]
    response_format: type[BaseModel]
    model: str | None
    max_tokens: int | None
    temperature: float
    kwargs: dict[str, Any]

    @property
    def system(self) -> str:
        for m in self.messages:
            if m.get("role") == "system":
                return m.get("content", "")
        return ""

    @property
    def user(self) -> str:
        for m in self.messages:
            if m.get("role") == "user":
                return m.get("content", "")
        return ""


@dataclass
class FakeLLMClient:
    """Scripted async double for ``agentkit.LLMClient``.

    Construct with :meth:`scripted` (a list of canned parsed objects, each paired
    with an optional ``Usage``) or push responses with :meth:`queue_parse`. Every
    ``parse`` pops the next scripted response and appends a :class:`ParseCall` to
    :attr:`parse_calls`; ``embed_texts`` returns deterministic vectors so RAG /
    clustering code paths run without a network.
    """

    model: str = "claude-sonnet"
    embed_model: str = "nomic-embed-text"
    max_tokens: int = 2048
    max_cost_usd: float = 0.10
    usage: Usage = field(default_factory=Usage)

    _parse_queue: deque[tuple[BaseModel, Usage]] = field(default_factory=deque, init=False)
    _complete_queue: deque[tuple[str, Usage]] = field(default_factory=deque, init=False)
    parse_calls: list[ParseCall] = field(default_factory=list, init=False)
    complete_calls: list[list[dict[str, str]]] = field(default_factory=list, init=False)
    embed_calls: list[list[str]] = field(default_factory=list, init=False)

    @classmethod
    def scripted(cls, responses: list[BaseModel | tuple[BaseModel, Usage]]) -> FakeLLMClient:
        c = cls()
        for r in responses:
            if isinstance(r, tuple):
                c.queue_parse(r[0], r[1])
            else:
                c.queue_parse(r)
        return c

    def queue_parse(self, parsed: BaseModel, usage: Usage | None = None) -> FakeLLMClient:
        self._parse_queue.append((parsed, usage or Usage()))
        return self

    def queue_complete(self, text: str, usage: Usage | None = None) -> FakeLLMClient:
        self._complete_queue.append((text, usage or Usage()))
        return self

    async def parse(
        self,
        *,
        messages: list[dict[str, str]],
        response_format: type[BaseModel],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> tuple[BaseModel, Usage]:
        self.parse_calls.append(
            ParseCall(
                messages=messages,
                response_format=response_format,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                kwargs=kwargs,
            )
        )
        if not self._parse_queue:
            raise AssertionError(
                f"FakeLLMClient.parse called with no scripted response left "
                f"(response_format={response_format.__name__}, model={model!r})"
            )
        parsed, usage = self._parse_queue.popleft()
        self.usage.add(usage)
        return parsed, usage

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> tuple[str, Usage]:
        self.complete_calls.append(messages)
        if not self._complete_queue:
            raise AssertionError("FakeLLMClient.complete called with no scripted response left")
        text, usage = self._complete_queue.popleft()
        self.usage.add(usage)
        return text, usage

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Deterministic per-text vectors (length-based) so similarity code runs
        without a network and is reproducible across runs."""
        self.embed_calls.append(texts)
        return [[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts]


def install_fake_llm(monkeypatch: pytest.MonkeyPatch, fake: FakeLLMClient) -> FakeLLMClient:
    """Install ``fake`` as the process-wide LLM client used by ``llm.client()``.

    Patches ``ultrahelpdesk.llm._client`` so ``parse_structured`` (and the graph
    nodes that call it) run end to end against the scripted fake — no key, no
    network — while exercising the real node bodies, cost accounting and routing.
    """
    from ultrahelpdesk import llm

    monkeypatch.setattr(llm, "_client", fake)
    return fake
