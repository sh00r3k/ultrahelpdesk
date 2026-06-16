"""LLM wrapper with built-in cost accounting — via the Acme gateway.

Routes through agentkit's async ``LLMClient`` (one OpenAI-compatible seam shared
by the whole fleet), so no separate Anthropic key is needed. Structured output
uses ``LLMClient.parse`` (the OpenAI ``beta...parse`` helper — schema-constrained,
validated against the Pydantic model), the direct analogue of Anthropic's
``messages.parse``. The gateway's ``claude-sonnet`` is used for the structured
nodes (minimax-m3, the fleet's chat default, does not reliably emit
schema-constrained output).

Every call returns the parsed result *and* a CostRecord derived from usage and
the tier's published price, so cost-per-request stays a property of the system.
The helpdesk keeps costing via ``tier.cost_usd`` (not agentkit's PRICES) because
graph.to_result sums CostRecord.cost_usd and the eval asserts per-node tier costs.
"""

from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel

from agentkit import LLMClient

from .config import ModelTier, settings
from .schemas import CostRecord

log = logging.getLogger("ultrahelpdesk.llm")

T = TypeVar("T", bound=BaseModel)

_client: LLMClient | None = None


def client() -> LLMClient:
    """The process-wide async agentkit LLMClient, built lazily from settings.

    ``LLMClient.from_settings`` reads llm_base_url/llm_api_key/llm_model/embed_*/
    llm_max_tokens/llm_max_cost_usd/langfuse_enabled off the Settings(BaseAgentSettings),
    so langfuse tracing (langfuse.openai.AsyncOpenAI) and the cost ceiling are
    inherited — the structured ``parse`` call carries the same trace kwargs."""
    global _client
    if _client is None:
        _client = LLMClient.from_settings(settings)
    return _client


async def parse_structured(
    *,
    node: str,
    tier: ModelTier,
    system: str,
    user: str,
    output_format: type[T],
    max_tokens: int = 2048,
) -> tuple[T, CostRecord]:
    """Call the gateway and return a validated `output_format` instance + its cost.

    Uses agentkit's async ``LLMClient.parse`` so the response is schema-constrained
    (validated against the Pydantic model). The model arg is ``tier.model_id`` and
    the cost is computed from ``tier.cost_usd(prompt, completion)`` — the per-node
    tier cost the graph/eval depend on. agentkit's own cost ceiling is a secondary
    guard; the helpdesk's per-ticket budget check lives in graph.to_result.
    """
    parsed, usage = await client().parse(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format=output_format,
        model=tier.model_id,
        max_tokens=max_tokens,
    )
    cost = CostRecord(
        node=node,
        model_id=tier.model_id,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost_usd=tier.cost_usd(usage.prompt_tokens, usage.completion_tokens),
    )
    return parsed, cost
