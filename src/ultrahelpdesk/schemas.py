"""Pydantic models — the typed contracts between agent nodes and the API.

These double as structured-output schemas: classify/resolve constrain Claude's
response via `messages.parse(output_format=...)`, so the model returns validated
objects rather than free text we have to parse.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from .pricing import AIMode


class Role(StrEnum):
    """Principal role asserted by the host token; the only roles we trust."""

    user = "user"
    manager = "manager"


class TicketStatus(StrEnum):
    """Ticket lifecycle states (see architecture §2 state machine)."""

    open = "open"
    pending_human = "pending_human"
    resolved = "resolved"
    closed = "closed"


class Principal(BaseModel):
    """Verified identity derived from the host JWT. `tenant` == token `iss`."""

    tenant: str
    role: Role
    sub: str
    name: str | None = None


class Tenant(BaseModel):
    """A registered host. `hmac_secret` verifies its tokens; `ai_mode` drives orchestration."""

    id: str
    name: str
    hmac_secret: str
    ai_mode: AIMode = AIMode.off
    kb_namespace: str = ""


class Ticket(BaseModel):
    """A chat thread. `opened_by` is the user's host-side sub.

    The `external_*`/`intent`/`urgency`/`classified`/`draft`/`source` fields back
    the support-intelligence layer: a ticket may originate inside the helpdesk
    (source=None) or be PUSHED in from a product via the webhook (source=tenant,
    external_id=the product's ticket id). For ingested tickets the helpdesk runs
    intent+draft in draft_only — it never sends the draft back to the product user.
    """

    id: str
    tenant_id: str
    subject: str
    status: TicketStatus = TicketStatus.open
    opened_by: str
    created_at: datetime
    updated_at: datetime
    # --- support-intelligence (ingested / analysed tickets) ---------------
    source: str | None = None  # None = native helpdesk ticket; else = origin product (= tenant)
    external_id: str | None = None  # the product's own ticket id (idempotency key)
    external_status: str | None = None  # raw product status string (pre-normalisation)
    external_category: str | None = None  # product category, or product_ai category passthrough
    rating: int | None = None  # CSAT 1..5 if the product captured one
    intent: str | None = None  # helpdesk-derived intent label (free text)
    urgency: str | None = None  # helpdesk-derived urgency (low|medium|high)
    classified: bool = False  # True once intent+draft computed OR product_ai passed through
    draft: str | None = None  # the draft answer (helpdesk-generated or product_ai suggested_reply)


class Message(BaseModel):
    """One turn in a ticket thread. AI turns set is_ai=True, author_sub="ai".

    author_role uses Role (user/manager); AI-authored messages are flagged by
    is_ai and conventionally carry author_role=Role.manager + author_sub="ai",
    so the column stays a clean Role enum with no extra variant.
    """

    id: str
    ticket_id: str
    author_role: Role
    author_sub: str
    body: str
    is_ai: bool = False
    created_at: datetime


class Urgency(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class Category(StrEnum):
    billing = "billing"
    technical = "technical"
    account = "account"
    how_to = "how_to"
    other = "other"


class Classification(BaseModel):
    """Output of the classify node (Haiku, structured)."""

    category: Category
    urgency: Urgency
    language: str = Field(description="ISO 639-1 code of the ticket language, e.g. 'en', 'ru'")
    needs_human: bool = Field(description="True if the request inherently requires a human")


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    score: float


class Resolution(BaseModel):
    """Output of the resolve node (Sonnet, grounded + structured)."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confident: bool = Field(description="False when retrieved context is insufficient to answer")
    # NOTE: NO ge/le here. Pydantic emits those as JSON-schema minimum/maximum,
    # which Anthropic's structured-output (output_config.format.schema) REJECTS for
    # number types ("maximum, minimum are not supported") → a 400 on every call.
    # The 0.0–1.0 range is conveyed in the description and clamped in decide().
    confidence: float = Field(
        0.0,
        description=(
            "How sure you are, from 0.0 to 1.0, that the answer FULLY and correctly "
            "resolves the question using ONLY the reference info. Be conservative: use "
            "≥0.8 only when the reference clearly covers it. The product auto-answers the "
            "user ONLY at ≥0.8; below that a human operator takes over — do not inflate."
        ),
    )


class CostRecord(BaseModel):
    """Per-node cost, accumulated across the ticket."""

    node: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class TicketResult(BaseModel):
    """The public REST/MCP response."""

    ticket_id: str
    classification: Classification | None = None
    resolution: Resolution | None = None
    escalated: bool = False
    escalation_summary: str | None = None
    total_cost_usd: float = 0.0
    over_budget: bool = False  # True when total_cost_usd exceeded the per-ticket soft budget
    trace_id: str | None = None


# --- support-intelligence: webhook ingest contract -----------------------


class WebhookEvent(StrEnum):
    """Lifecycle event a product pushes to the helpdesk webhook."""

    created = "created"
    updated = "updated"
    message = "message"


class WebhookMessage(BaseModel):
    """One message in a pushed ticket. `author` is the product-side role.

    `ai` (product's own AI/bot turn) is distinct from `staff`; `is_internal`
    marks notes the end user never saw (excluded from intent/draft analysis).
    """

    author: str  # user | staff | bot | ai
    body: str = Field(max_length=100_000)  # SEC-06: cap untrusted pushed message bodies
    is_internal: bool = False
    created_at: datetime | None = None


class WebhookProductAI(BaseModel):
    """Triage the product already did (e.g. demo). Passed through verbatim —
    the helpdesk does NOT re-draft what a product has already drafted."""

    category: str | None = None
    summary: str | None = None
    suggested_reply: str | None = None
    confidence: float | None = None
    needs_human: bool | None = None


class WebhookTicket(BaseModel):
    """The webhook body (contract in CTX). Validated before upsert."""

    event: WebhookEvent
    external_id: str
    subject: str = Field("", max_length=2_000)  # SEC-06: cap untrusted pushed subject
    status: str = ""
    category: str | None = None
    rating: int | None = None
    opened_by: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    messages: list[WebhookMessage] = Field(default_factory=list)
    product_ai: WebhookProductAI | None = None


# --- support-intelligence: stats + reports -------------------------------


class SupportStats(BaseModel):
    """ok/not-ok + breakdowns for a tenant (or combined when tenant is None)."""

    tenant: str | None = None
    total: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_urgency: dict[str, int] = Field(default_factory=dict)
    resolution_rate: float = 0.0
    avg_csat: float | None = None
    pct_unresolved: float = 0.0
    ok: int = 0
    not_ok: int = 0


class SupportReport(BaseModel):
    """A persisted LLM insights report over a window of tickets."""

    id: str
    tenant_id: str
    scope: str  # 'tenant' | 'fleet'
    period_start: datetime
    period_end: datetime
    markdown: str
    stats: dict[str, Any]
    created_at: datetime


class RecurringIssue(BaseModel):
    title: str
    count: int = 0
    example_ticket_ids: list[str] = Field(default_factory=list)


class SuspectedBug(BaseModel):
    title: str
    rationale: str
    severity: str = Field(description="high | medium | low")


class DevTask(BaseModel):
    """A product/engineering work item distilled from a cluster of bug- or
    dev-category support tickets — the migrated `support_dev_tasks` tracker
    (decision 3). Surfaced in the insights report and via GET /admin/issues so
    the team can act on what users actually report."""

    title: str
    severity: str = Field(description="high | medium | low")
    count: int = Field(default=0, description="How many tickets cluster under this task")
    example_ticket_ids: list[str] = Field(default_factory=list)
    suggested_fix: str = Field(default="", description="Concrete suggested remediation")


class Insights(BaseModel):
    """Structured output of the insights LLM pass over cluster summaries."""

    top_recurring_issues: list[RecurringIssue] = Field(default_factory=list)
    suspected_bugs: list[SuspectedBug] = Field(default_factory=list)
    dev_tasks: list[DevTask] = Field(
        default_factory=list,
        description="Actionable engineering tasks from bug/dev-category clusters",
    )
    attention: list[str] = Field(default_factory=list, description="What to pay attention to")
    quick_wins: list[str] = Field(default_factory=list)
