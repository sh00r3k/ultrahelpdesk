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

from typing import TypeVar, cast

from agentkit import LLMClient, Usage, get_logger
from opentelemetry import trace
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import ModelTier, settings
from .schemas import CostRecord

log = get_logger("ultrahelpdesk.llm")

# No-op until observability.setup_tracing installs a provider — a span per
# gateway call (with node/model/token attrs) costs nothing when OTel is off.
tracer = trace.get_tracer("ultrahelpdesk.llm")

T = TypeVar("T", bound=BaseModel)

_client: LLMClient | None = None

# Per-request timeout (seconds) and retry budget for the gateway ``parse`` call.
# Read off Settings when present (the operator may tune them) with safe defaults,
# so a stalled or transiently-5xx gateway fails fast and is retried with backoff
# instead of hanging a request indefinitely (F17). Retries are scoped to
# *transient* transport faults — never to a refusal / schema-miss / cost-ceiling,
# which are deterministic and must surface immediately.
_LLM_TIMEOUT_S: float = float(getattr(settings, "llm_request_timeout_s", 30.0))
_LLM_MAX_ATTEMPTS: int = int(getattr(settings, "llm_max_attempts", 3))

# OpenAI's transient transport errors. Imported defensively so a packaging change
# can't break import; the tuple is empty (retry disabled) if openai is absent.
try:
    from openai import (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )

    _TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
        APITimeoutError,
        APIConnectionError,
        InternalServerError,
        RateLimitError,
    )
except Exception:  # noqa: BLE001 - openai shape change must not break import
    _TRANSIENT_ERRORS = ()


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


@retry(
    retry=retry_if_exception_type(_TRANSIENT_ERRORS)
    if _TRANSIENT_ERRORS
    else retry_if_exception_type(()),
    stop=stop_after_attempt(_LLM_MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=0.5, max=8),
    reraise=True,
)
async def _parse_with_retry(
    *,
    messages: list[dict[str, str]],
    output_format: type[T],
    model_id: str,
    max_tokens: int,
) -> tuple[T, Usage]:
    """``client().parse`` with a per-request timeout + bounded retry on transient
    gateway faults (5xx / connection / timeout / rate-limit). Refusals, schema
    misses and cost-ceiling breaches are NOT retried (they raise non-transient
    types tenacity ignores), so deterministic failures still surface at once."""
    # agentkit ships no py.typed, so parse() is seen as untyped (-> Any).
    return cast(
        "tuple[T, Usage]",
        await client().parse(
            messages=messages,
            response_format=output_format,
            model=model_id,
            max_tokens=max_tokens,
            timeout=_LLM_TIMEOUT_S,
        ),
    )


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
    with tracer.start_as_current_span("llm.parse_structured") as span:
        span.set_attribute("llm.node", node)
        span.set_attribute("llm.model", tier.model_id)
        parsed, usage = await _parse_with_retry(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output_format=output_format,
            model_id=tier.model_id,
            max_tokens=max_tokens,
        )
        cost = CostRecord(
            node=node,
            model_id=tier.model_id,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=tier.cost_usd(usage.prompt_tokens, usage.completion_tokens),
        )
        span.set_attribute("llm.input_tokens", usage.prompt_tokens)
        span.set_attribute("llm.output_tokens", usage.completion_tokens)
        span.set_attribute("llm.cost_usd", cost.cost_usd)
        return parsed, cost
