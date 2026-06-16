"""LLM wrapper with built-in cost accounting — via the Acme gateway.

Routes through the OpenAI-compatible gateway (LiteLLM @ gateway.example.com) instead of
the Anthropic SDK, so no separate Anthropic key is needed — the whole fleet
shares one gateway. Structured output uses the OpenAI ``beta...parse`` helper
(schema-constrained, validated against the Pydantic model), the direct analogue
of Anthropic's ``messages.parse``. The gateway's ``claude-sonnet`` is used for
the structured nodes (minimax-m3, the fleet's chat default, does not reliably
emit schema-constrained output — it is a reasoning model that overruns the
token budget before producing JSON).

Every call returns the parsed result *and* a CostRecord derived from usage and
the tier's published price, so cost-per-request stays a property of the system.
"""

from __future__ import annotations

import logging
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from .config import ModelTier, settings
from .schemas import CostRecord

log = logging.getLogger("ultrahelpdesk.llm")

T = TypeVar("T", bound=BaseModel)

_client: OpenAI | None = None


def _openai_class() -> type[OpenAI]:
    """Pick the OpenAI client class for the structured-output calls.

    When ``settings.langfuse_enabled`` is true, use langfuse 2.x's drop-in
    OpenAI integration (``langfuse.openai.OpenAI``) so every classify/resolve/
    insights call is traced — no langchain needed (works on langchain-core 1.x).
    The langchain CallbackHandler path silently no-ops on this stack, so the
    openai-wrapper is now the primary tracing mechanism. If the integration is
    missing/incompatible, degrade silently to the plain SDK. Disabled (the
    default for tests/dev): always the plain ``openai`` SDK — zero change.
    """
    if not settings.langfuse_enabled:
        return OpenAI
    try:
        from langfuse.openai import OpenAI as LangfuseOpenAI
    except Exception:  # noqa: BLE001 - missing/incompatible SDK must not break runs
        log.warning("langfuse enabled but langfuse.openai import failed; using plain client")
        return OpenAI
    log.info("langfuse.openai tracing enabled for ultrahelpdesk LLM calls")
    return LangfuseOpenAI


def _trace_kwargs() -> dict:
    """Per-call langfuse kwargs (metadata/tags); empty when tracing is disabled
    so the plain SDK sees no unexpected extras."""
    if not settings.langfuse_enabled:
        return {}
    return {"metadata": {"agent": "ultrahelpdesk"}, "tags": ["ultrahelpdesk"]}


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = _openai_class()(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or settings.anthropic_api_key or "noauth",
        )
    return _client


def parse_structured(
    *,
    node: str,
    tier: ModelTier,
    system: str,
    user: str,
    output_format: type[T],
    max_tokens: int = 2048,
) -> tuple[T, CostRecord]:
    """Call the gateway and return a validated `output_format` instance + its cost.

    Uses the OpenAI-compatible structured-output ``parse`` so the response is
    schema-constrained — the SDK validates against the Pydantic model.
    """
    resp = client().beta.chat.completions.parse(
        model=tier.model_id,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format=output_format,
        **_trace_kwargs(),
    )
    usage = resp.usage
    cost = CostRecord(
        node=node,
        model_id=tier.model_id,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        cost_usd=tier.cost_usd(
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        ),
    )
    message = resp.choices[0].message
    parsed = message.parsed
    if parsed is None:  # refusal or schema miss — surface, don't pretend
        reason = message.refusal or resp.choices[0].finish_reason
        raise RuntimeError(f"{node}: model returned no parseable output ({reason})")
    return parsed, cost
