"""LLM access for all agents through one OpenAI-compatible seam.

Chat goes to the external gateway (``llm_base_url``); embeddings go to the local
Ollama (``embed_base_url``, free). Every call is metered (tokens + USD estimate)
and a per-request USD ceiling is enforced so a runaway prompt cannot burn budget.

Why OpenAI-compatible and not a vendor SDK: web-ext-pipeline already speaks
OpenAI-compatible (gateway/Ollama/vast.ai) and ultrahelpdesk can be pointed at
the same gateway. One seam, swappable backend, no lock-in. Agents that genuinely
need the Anthropic SDK can install the ``anthropic`` extra and use it directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from agentkit.observability import get_logger

T = TypeVar("T", bound=BaseModel)

log = get_logger("agentkit.llm")


def _openai_async_class(settings) -> type[AsyncOpenAI]:  # noqa: ANN001
    """Return the AsyncOpenAI class to instantiate the chat client with.

    When ``settings.langfuse_enabled`` is true, prefer langfuse 2.x's drop-in
    OpenAI integration (``langfuse.openai.AsyncOpenAI``) which traces every
    chat/embedding call — no langchain required, so it works on langchain-core
    1.x. If the integration is missing or incompatible, degrade silently to the
    plain ``openai`` SDK so a bad/optional dep never breaks a run. When tracing
    is disabled (the default) the plain SDK is always used — zero change.
    """
    if not getattr(settings, "langfuse_enabled", False):
        return AsyncOpenAI
    try:
        from langfuse.openai import AsyncOpenAI as LangfuseAsyncOpenAI
    except Exception:  # noqa: BLE001 - missing/incompatible SDK must not break runs
        log.warning("llm.langfuse_openai_unavailable")
        return AsyncOpenAI
    log.info("llm.langfuse_openai_enabled", agent=getattr(settings, "agent_name", "agent"))
    return LangfuseAsyncOpenAI


def _langfuse_call_kwargs(settings) -> dict[str, Any]:  # noqa: ANN001
    """Per-call kwargs the langfuse.openai wrapper reads to tag/route a trace.

    The wrapper accepts ``name``/``metadata``/``tags`` kwargs on each create()
    call and strips them before forwarding to the OpenAI API; the plain SDK
    would reject them, so these are only attached when tracing is enabled.
    """
    if not getattr(settings, "langfuse_enabled", False):
        return {}
    agent = getattr(settings, "agent_name", "agent")
    return {"metadata": {"agent": agent}, "tags": [agent]}

# USD per 1M tokens (input, output). Extend as models are added; unknown models
# fall back to ZERO_PRICE and are metered as $0 with a warning (so cost caps
# never silently block, but you still see the gap in logs).
# Keyed by the gateway.example.com (LiteLLM) gateway model registry. Estimates only;
# the gateway is the billing source of truth. Unknown models meter $0 + warn.
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet": (3.0, 15.0),
    "gpt-5": (1.25, 10.0),
    "gemini-pro": (1.25, 5.0),
    "deepseek-chat": (0.3, 1.1),
    "deepseek-reasoner": (0.55, 2.2),
    "qwen3.5-flash": (0.1, 0.4),
    "qwen3.5-plus": (0.4, 1.2),
    "glm-5.1": (0.6, 2.2),
    "kimi-k2.6": (0.6, 2.5),
    "minimax-m3": (0.3, 1.2),
    "grok-4.3": (3.0, 15.0),
}
ZERO_PRICE = (0.0, 0.0)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cost_usd += other.cost_usd


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = PRICES.get(model, ZERO_PRICE)
    if model not in PRICES:
        log.warning("llm.unknown_model_price", model=model)
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000


class CostLimitExceeded(RuntimeError):
    """Raised when a single LLM call's estimated cost exceeds the configured ceiling."""


@dataclass
class LLMClient:
    """Thin async wrapper around two OpenAI-compatible endpoints + cost meter.

    Construct via :meth:`from_settings`. Accumulates usage across calls in
    ``self.usage`` so an agent can attach total spend to its result/trace.
    """

    chat: AsyncOpenAI
    embed: AsyncOpenAI
    model: str
    embed_model: str
    max_tokens: int = 2048
    max_cost_usd: float = 0.10
    usage: Usage = field(default_factory=Usage)
    # Langfuse per-call kwargs (name/metadata/tags) the langfuse.openai wrapper
    # consumes; empty when tracing is disabled so the plain SDK sees no extras.
    trace_kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings) -> "LLMClient":  # noqa: ANN001 - BaseAgentSettings
        async_openai = _openai_async_class(settings)
        return cls(
            chat=async_openai(
                base_url=settings.llm_base_url, api_key=settings.llm_api_key or "noauth"
            ),
            embed=async_openai(
                base_url=settings.embed_base_url, api_key=settings.embed_api_key or "ollama"
            ),
            model=settings.llm_model,
            embed_model=settings.embed_model,
            max_tokens=settings.llm_max_tokens,
            max_cost_usd=settings.llm_max_cost_usd,
            trace_kwargs=_langfuse_call_kwargs(settings),
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        **kwargs,
    ) -> tuple[str, Usage]:
        """One chat completion. Returns (text, usage). Enforces the cost ceiling."""
        mdl = model or self.model
        resp = await self.chat.chat.completions.create(
            model=mdl,
            messages=messages,
            max_tokens=max_tokens or self.max_tokens,
            temperature=temperature,
            **self.trace_kwargs,
            **kwargs,
        )
        u = resp.usage
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0),
            completion_tokens=getattr(u, "completion_tokens", 0),
            cost_usd=estimate_cost(
                mdl,
                getattr(u, "prompt_tokens", 0),
                getattr(u, "completion_tokens", 0),
            ),
        )
        if usage.cost_usd > self.max_cost_usd:
            log.error(
                "llm.cost_exceeded",
                model=mdl,
                cost_usd=round(usage.cost_usd, 4),
                ceiling=self.max_cost_usd,
            )
            raise CostLimitExceeded(f"{usage.cost_usd:.4f} USD > ceiling {self.max_cost_usd}")
        self.usage.add(usage)
        text = resp.choices[0].message.content or ""
        log.info(
            "llm.complete",
            model=mdl,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=round(usage.cost_usd, 5),
        )
        return text, usage

    async def parse(
        self,
        *,
        messages: list[dict[str, str]],
        response_format: type[T],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        **kwargs,
    ) -> tuple[T, Usage]:
        """One schema-constrained chat completion. Returns (parsed, usage).

        Mirrors :meth:`complete` (same cost ceiling + usage accounting) but uses
        the OpenAI ``beta...parse`` helper so the response is validated against a
        Pydantic ``response_format``. AsyncOpenAI and ``langfuse.openai.AsyncOpenAI``
        both expose ``.beta.chat.completions.parse``, so langfuse tracing of
        structured calls is preserved via ``self.trace_kwargs``.

        Raises ``RuntimeError`` when the model returns no parseable output
        (refusal / schema miss), surfacing the refusal or finish_reason.
        """
        mdl = model or self.model
        resp = await self.chat.beta.chat.completions.parse(
            model=mdl,
            messages=messages,
            max_tokens=max_tokens or self.max_tokens,
            temperature=temperature,
            response_format=response_format,
            **self.trace_kwargs,
            **kwargs,
        )
        u = resp.usage
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) if u else 0,
            completion_tokens=getattr(u, "completion_tokens", 0) if u else 0,
            cost_usd=estimate_cost(
                mdl,
                getattr(u, "prompt_tokens", 0) if u else 0,
                getattr(u, "completion_tokens", 0) if u else 0,
            ),
        )
        if usage.cost_usd > self.max_cost_usd:
            log.error(
                "llm.cost_exceeded",
                model=mdl,
                cost_usd=round(usage.cost_usd, 4),
                ceiling=self.max_cost_usd,
            )
            raise CostLimitExceeded(f"{usage.cost_usd:.4f} USD > ceiling {self.max_cost_usd}")
        self.usage.add(usage)
        message = resp.choices[0].message
        parsed = message.parsed
        if parsed is None:  # refusal or schema miss — surface, don't pretend
            reason = message.refusal or resp.choices[0].finish_reason
            raise RuntimeError(f"model returned no parseable output ({reason})")
        log.info(
            "llm.parse",
            model=mdl,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=round(usage.cost_usd, 5),
        )
        return parsed, usage

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed via local Ollama (free). Used for RAG / uniqueness / similarity."""
        resp = await self.embed.embeddings.create(
            model=self.embed_model, input=texts, **self.trace_kwargs
        )
        return [d.embedding for d in resp.data]
