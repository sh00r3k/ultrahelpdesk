"""Configuration (framework/infra Settings).

The pure model-tier / pricing table and the per-tenant AI policy enum now live
in the framework-free `pricing` module (ARCH-001 / ARCH-004) so importing a
domain type never drags in agentkit / pydantic-settings. They are re-exported
here for backward compatibility — existing `from .config import AIMode,
ModelTier, NODE_TIERS, HAIKU, ...` call sites keep working unchanged.
"""

from __future__ import annotations

from agentkit import BaseAgentSettings
from pydantic import AliasChoices, Field, computed_field

# Backward-compatible re-exports — the canonical home is `.pricing` (framework-free).
from .pricing import (
    GATEWAY_STRUCTURED_MODEL,
    HAIKU,
    NODE_TIERS,
    OPUS,
    SONNET,
    AIMode,
    ModelTier,
)

__all__ = [
    "GATEWAY_STRUCTURED_MODEL",
    "HAIKU",
    "NODE_TIERS",
    "OPUS",
    "SONNET",
    "AIMode",
    "ModelTier",
    "Settings",
    "settings",
]


class Settings(BaseAgentSettings):  # type: ignore[misc]  # agentkit untyped (no py.typed): BaseAgentSettings is Any
    # Built ON agentkit's BaseAgentSettings — the helpdesk is a fleet agent that
    # consumes the platform toolkit. The shared infra/identity fields come from the
    # base; the helpdesk-specific fields below extend it. agentkit helpers
    # (LLMClient, verify_token, get_logger) read agentkit's field NAMES, so a few
    # are aliased to the helpdesk's existing prod env vars so deployed config keeps
    # working unchanged.
    agent_name: str = "helpdesk"
    # agentkit.LLMClient embeds via embed_base_url/embed_model — also accept the
    # helpdesk's EMBEDDINGS_* env names.
    embed_base_url: str = Field(
        "http://host.docker.internal:11434/v1",
        validation_alias=AliasChoices("embed_base_url", "embeddings_base_url"),
    )
    embed_model: str = Field(
        "nomic-embed-text",
        validation_alias=AliasChoices("embed_model", "embeddings_model"),
    )
    # agentkit.verify_token (ops/fleet JWT) reads jwt_secret — alias to OPS_JWT_SECRET.
    jwt_secret: str = Field("", validation_alias=AliasChoices("jwt_secret", "ops_jwt_secret"))
    # agentkit.LLMClient.parse/complete enforce a PER-CALL cost ceiling (agentkit
    # default 0.10). The helpdesk's resolve node uses claude-sonnet with a grounded
    # KB context, which can legitimately exceed $0.10 on a large context — raise the
    # ceiling so a normal grounded draft never trips it. The helpdesk's own
    # per-ticket soft budget (ultrahelpdesk_max_cost_per_ticket) is unchanged.
    llm_max_cost_usd: float = 1.0

    # Chat LLM via the Acme gateway (OpenAI-compatible LiteLLM). No Anthropic key
    # needed; anthropic_api_key is kept only as a legacy fallback credential.
    llm_base_url: str = "https://your-gateway.example.com/v1"
    llm_api_key: str = ""
    anthropic_api_key: str = ""
    # Embeddings for the insights clustering pass: Ollama nomic-embed-text over
    # the OpenAI-compatible /v1 (768-dim). Defaults to the host-docker bridge.
    embeddings_base_url: str = "http://host.docker.internal:11434/v1"
    # Fleet ops: a token signed with this (the shared fleet JWT secret) unlocks
    # the read-only cross-tenant /admin/overview consumed by the dashboard.
    # Distinct from per-tenant HMAC secrets used for normal user/manager auth.
    ops_jwt_secret: str = ""
    # --- Langfuse v2 tracing (additive, OFF by default) -------------------
    # When langfuse_enabled is true the LangGraph runs (live ticket path, the
    # analyze batch, and the insights LLM pass) attach a langfuse.callback
    # CallbackHandler so execution traces land in the self-hosted Langfuse v2.
    # Default off so tests/dev attach NOTHING and behaviour is unchanged. Keys
    # are supplied by the host .env (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY);
    # never hardcoded. SDK pinned to 2.x (v3 SDK targets the v3 server).
    langfuse_enabled: bool = False
    langfuse_host: str = "http://langfuse:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    # The helpdesk uses its OWN explicit DSN (its sync psycopg store), overriding
    # agentkit's composed postgres_* DSN. Read from DATABASE_URL (prod) / db_dsn.
    db_dsn: str = Field(
        "postgresql://ultrahelpdesk:ultrahelpdesk@localhost:5432/ultrahelpdesk",
        validation_alias=AliasChoices("database_url", "db_dsn"),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> str:
        return self.db_dsn

    ultrahelpdesk_max_cost_per_ticket: float = 0.05
    # --- OpenTelemetry tracing (additive, OFF by default) -----------------
    # Bound to the standard env var OTEL_EXPORTER_OTLP_ENDPOINT (the OTel
    # convention) and the legacy `otel_exporter_otlp_endpoint` name. When EMPTY
    # (tests, dev), observability.setup_tracing is a hard no-op: no provider, no
    # instrumentation, no exporter — the suite needs no collector and stays
    # deterministic. Supply the collector URL in prod to start emitting spans.
    otel_endpoint: str = Field(
        "",
        validation_alias=AliasChoices(
            "otel_endpoint",
            "otel_exporter_otlp_endpoint",
        ),
    )
    # Resource service.name attached to every span (OTel resource attribute).
    otel_service_name: str = "ultrahelpdesk"
    # When true, the FastAPI app's lifespan swaps the dev InMemoryStore for a
    # PgStore(database_url) and runs init_schema() once at startup. Default false
    # so the unit suite (which never sets it) keeps the zero-infra in-memory
    # store; the prod container sets APP_ENV=production in its host .env.
    app_env: str = "development"
    # Embedding model + dimensionality for the KB retriever (kb_chunk.embedding is
    # vector(embeddings_dim)). nomic-embed-text is 768-dim; keep these in sync with
    # the DDL if a different model is ever used.
    embeddings_model: str = "nomic-embed-text"
    embeddings_dim: int = 768
    # Whether the resolve node grounds drafts via PgVectorRetriever (Postgres +
    # pgvector + Ollama embeddings). Defaults to FALSE so the unit suite — which
    # never sets it and has no DB — keeps the zero-infra InMemoryRetriever; the
    # prod container sets USE_PGVECTOR=true (and APP_ENV=production) in its .env.
    use_pgvector: bool = False
    # How many KB chunks the resolve node retrieves to ground a draft.
    rag_top_k: int = 4
    # --- background scheduler (APScheduler) -------------------------------
    # The daily batch pipeline (analyze → insights/generate, + a KB-refresh hook)
    # runs under an AsyncIOScheduler started in the FastAPI lifespan. It is gated
    # on the SAME prod flag as the PgStore swap (use_pg_store) so the unit suite —
    # which never sets APP_ENV and drives the app via TestClient — NEVER starts a
    # background scheduler. `scheduler_enabled` lets prod turn it off explicitly
    # (e.g. a second replica that should not double-run the batch).
    scheduler_enabled: bool = True
    # Daily run time (the agent's local tz). Hour/minute are split out so the cron
    # trigger is trivial to build and to assert in tests; default 03:00.
    scheduler_cron_hour: int = 3
    scheduler_cron_minute: int = 0
    # Insights window the scheduled generate pass covers, in days.
    scheduler_insights_period_days: int = 30
    # --- HTTP server + CORS (consumed by the api/composition + cli serve) -----
    # Bind address for the ASGI server (`helpdesk serve`); read from HOST/PORT so
    # the prod container can pin them without code edits. web_concurrency mirrors
    # the gunicorn/uvicorn worker count env (1 keeps the in-process scheduler
    # single-runner; >1 expects scheduler_enabled=false on the extra replicas).
    host: str = "0.0.0.0"
    port: int = 8000
    web_concurrency: int = 1
    # CORS allowlist for the browser widget/staff console. Empty = same-origin
    # only (the api layer must NEVER fall back to "*"). Supply the exact origins
    # (scheme+host+port) in prod, e.g. ["https://app.example.com"].
    cors_allow_origins: list[str] = Field(default_factory=list)
    # Dev-only HMAC secret used to seed the DEFAULT_TENANT in the in-memory store
    # (never under use_pg_store). Overridable so it is not a committed constant
    # baked into the image; only ever used in development.
    dev_hmac_secret: str = "dev-secret-change-me"

    @property
    def use_pg_store(self) -> bool:
        return self.app_env.lower() in {"production", "prod", "staging"}

    @property
    def run_scheduler(self) -> bool:
        """Whether the FastAPI lifespan should start the background scheduler.

        True only in a prod-like env (use_pg_store) AND when not explicitly
        disabled. The unit suite never sets APP_ENV, so this is False under tests
        and no AsyncIOScheduler is ever created during the TestClient lifespan."""
        return self.use_pg_store and self.scheduler_enabled

    def validate_runtime_secrets(self) -> Settings:
        """Fail loudly when a prod-like env has weak/empty signing secrets.

        SEC-03: ops_jwt_secret / jwt_secret default to "" which silently weakens
        (or disables) auth. In a prod-like env (use_pg_store) both must be
        present and >=32 bytes; otherwise refuse to boot rather than ship a
        bypass. Invoked when the process-wide `settings` singleton is built
        (below) so a misconfigured prod deploy crashes at import/boot; isolated
        unit constructions of Settings (e.g. property tests) are unaffected.
        """
        if not self.use_pg_store:
            return self
        min_len = 32
        weak = [
            name
            for name, value in (
                ("ops_jwt_secret", self.ops_jwt_secret),
                ("jwt_secret", self.jwt_secret),
            )
            if len(value.encode("utf-8")) < min_len
        ]
        if weak:
            raise ValueError(
                "Weak/empty signing secret(s) in a production env "
                f"(app_env={self.app_env!r}): {', '.join(weak)} must be "
                f">= {min_len} bytes. Set them via the host environment."
            )
        return self


settings = Settings().validate_runtime_secrets()
