"""Model-tier / pricing table and per-tenant AI policy — framework-free domain.

This module holds pure data with no framework dependency (only stdlib +
dataclasses + enum). It is the cost-performance heart of the agent: each agent
node is mapped to the cheapest model that does its job well, and pricing is
colocated so cost-per-request can be computed from token usage with no external
lookup.

Kept import-clean (no agentkit / pydantic-settings) so the domain layer and the
import-linter `forbidden` contracts can depend on it inward without dragging in
the framework settings object (see ARCH-001 / ARCH-004).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AIMode(StrEnum):
    """How the AI first-responder behaves for a tenant (per-tenant setting)."""

    off = "off"  # pure human helpdesk; no AI
    draft_only = "draft_only"  # AI drafts a reply; a manager reviews & sends
    autoresolve = "autoresolve"  # AI answers the user directly, escalates when unsure


@dataclass(frozen=True)
class ModelTier:
    """A model plus its published price, so we can cost a request from usage."""

    model_id: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000 * self.input_usd_per_mtok
            + output_tokens / 1_000_000 * self.output_usd_per_mtok
        )


# Gateway model registry (gateway.example.com) exposes only `claude-sonnet` from the
# Claude family, and it is the one that reliably does schema-constrained output.
# Tiers therefore collapse onto it; pricing is the gateway estimate for sonnet.
# (If the gateway later registers a cheaper structured-capable model, point the
# narrow nodes at it here — the tier indirection is preserved for exactly that.)
GATEWAY_STRUCTURED_MODEL = "claude-sonnet"
HAIKU = ModelTier(GATEWAY_STRUCTURED_MODEL, input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)
SONNET = ModelTier(GATEWAY_STRUCTURED_MODEL, input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)
OPUS = ModelTier(GATEWAY_STRUCTURED_MODEL, input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)

# Node → tier mapping (see ADR-0003). All map to the gateway structured model.
NODE_TIERS: dict[str, ModelTier] = {
    "classify": HAIKU,
    "resolve": SONNET,
    "escalate": HAIKU,
    "resolve_high_stakes": OPUS,
}
