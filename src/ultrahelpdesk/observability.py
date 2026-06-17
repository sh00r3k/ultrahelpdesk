"""Langfuse tracing — purely additive instrumentation for the LangGraph runs.

PRIMARY tracing is now the langfuse.openai wrapper in ``llm.py``: when enabled,
the structured classify/resolve/insights calls go through ``langfuse.openai`` so
every chat call is traced with no langchain dependency (works on
langchain-core 1.x). The ``langfuse.callback.CallbackHandler`` used by
``callback_handler``/``run_config`` below is a DEMOTED thin fallback — it needs
the legacy ``langchain<0.4`` layout and silently no-ops on the modern stack, so
it is kept only as a guarded fallback for legacy-pinned deployments.

A self-hosted Langfuse v2 server collects execution traces. Tracing is OFF by
default: when `settings.langfuse_enabled` is false/unset (tests, dev)
`callback_handler` returns None and `run_config` returns an empty dict, so
NOTHING is attached and behaviour is unchanged. The langfuse SDK is pinned to
2.x (`langfuse>=2.50,<3`).

Keys are NEVER hardcoded — they come from the host .env via Settings
(LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY); the operator fills the values in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentkit import get_logger
from langchain_core.runnables import RunnableConfig

from .config import settings

if TYPE_CHECKING:
    from fastapi import FastAPI

    from .config import Settings

log = get_logger("ultrahelpdesk.observability")

# Guard so a repeated lifespan/import never builds a second TracerProvider or
# double-instruments httpx (FastAPIInstrumentor self-guards per-app; this covers
# the process-global provider + the HTTPX client instrumentor).
_tracing_configured = False


def setup_tracing(app: FastAPI, settings: Settings) -> None:
    """Wire OpenTelemetry tracing onto the FastAPI app — INERT unless configured.

    Production-grade but OFF by default: if ``settings.otel_endpoint`` is falsy
    (the test/dev default) this returns immediately — no TracerProvider, no
    exporter, no instrumentation — so the suite needs no OTLP collector and stays
    deterministic. When an endpoint IS set, it installs a TracerProvider with a
    ``service.name`` resource, a BatchSpanProcessor → OTLP/HTTP exporter, and
    instruments FastAPI (excluding the probe/scrape routes) and the httpx client
    that fronts the LLM gateway. Idempotent: a second call is a no-op.

    The OTel libraries ship no type stubs (``ignore_missing_imports`` is on), so
    every value crossing from them is annotated locally to keep OUR code strict.
    """
    global _tracing_configured
    endpoint = settings.otel_endpoint
    if not endpoint:
        log.debug("otel disabled")
        return
    if _tracing_configured:
        return

    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource: Resource = Resource.create({"service.name": settings.otel_service_name})
    provider: TracerProvider = TracerProvider(resource=resource)
    exporter: OTLPSpanExporter = OTLPSpanExporter(endpoint=endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    # Probe/scrape routes are high-frequency and carry no useful trace signal.
    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics.json")
    HTTPXClientInstrumentor().instrument()

    _tracing_configured = True
    log.info("otel enabled", endpoint=endpoint, service=settings.otel_service_name)


def callback_handler(
    *,
    tenant: str | None = None,
    ticket_id: str | None = None,
    run_name: str | None = None,
) -> Any | None:
    """Build a Langfuse v2 CallbackHandler when tracing is enabled, else None.

    Returns None whenever `settings.langfuse_enabled` is false or the SDK is not
    installed / misconfigured — tracing must never break a run. Trace metadata
    (agent name, tenant, ticket_id) is attached so traces are findable in
    Langfuse; `run_name` labels the trace (e.g. "live-ticket", "analysis-batch").
    """
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse.callback import CallbackHandler
    except Exception:  # noqa: BLE001 - missing/incompatible SDK must not break runs
        log.warning("langfuse enabled but SDK import failed; tracing disabled for this run")
        return None
    metadata: dict[str, Any] = {"agent": "ultrahelpdesk"}
    if tenant is not None:
        metadata["tenant"] = tenant
    if ticket_id is not None:
        metadata["ticket_id"] = ticket_id
    tags = ["ultrahelpdesk"]
    if tenant is not None:
        tags.append(f"tenant:{tenant}")
    try:
        return CallbackHandler(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            trace_name=run_name or "ultrahelpdesk",
            metadata=metadata,
            tags=tags,
        )
    except Exception:  # noqa: BLE001 - bad keys / unreachable host: degrade silently
        log.warning("langfuse CallbackHandler init failed; tracing disabled for this run")
        return None


def run_config(
    *,
    tenant: str | None = None,
    ticket_id: str | None = None,
    run_name: str | None = None,
) -> RunnableConfig:
    """LangGraph `config` dict carrying the Langfuse callback when enabled.

    Returns `{"callbacks": [handler]}` when tracing is on, else `{}` so a disabled
    run passes an empty config — identical behaviour to before this module existed.
    Spread into `.invoke(state, **? )` via `graph.invoke(state, config=run_config(...))`.
    """
    handler = callback_handler(tenant=tenant, ticket_id=ticket_id, run_name=run_name)
    return {"callbacks": [handler]} if handler is not None else {}


def trace_insights_llm(insights_llm: Any, *, tenant: str) -> Any:
    """Wrap the insights LLM callable so its run is traced in Langfuse when enabled.

    The insights pass calls the OpenAI gateway directly (not a LangChain model), so
    a LangChain callback would see nothing; instead we open a Langfuse `trace`
    around the call via the v2 client and record input/output. When tracing is
    disabled (or the SDK is missing/misconfigured) the ORIGINAL callable is
    returned unchanged — zero behaviour change. `insights_llm` is the async
    `(system, user) -> Insights` callable; the returned wrapper has the same
    (async) signature."""
    if not settings.langfuse_enabled:
        return insights_llm
    try:
        from langfuse import Langfuse
    except Exception:  # noqa: BLE001
        log.warning("langfuse enabled but SDK import failed; insights tracing disabled")
        return insights_llm
    try:
        lf = Langfuse(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
        )
    except Exception:  # noqa: BLE001
        log.warning("langfuse client init failed; insights tracing disabled")
        return insights_llm

    async def _traced(system: str, user: str) -> Any:
        trace = lf.trace(
            name="insights-llm",
            metadata={"agent": "ultrahelpdesk", "tenant": tenant},
            tags=["ultrahelpdesk", f"tenant:{tenant}", "insights"],
            input={"system": system, "user": user},
        )
        try:
            result = await insights_llm(system, user)
        except Exception as exc:  # noqa: BLE001
            try:
                trace.update(level="ERROR", status_message=str(exc))
            finally:
                lf.flush()
            raise
        try:
            trace.update(output=result)
            lf.flush()
        except Exception:  # noqa: BLE001 - tracing must never break the pass
            pass
        return result

    return _traced
