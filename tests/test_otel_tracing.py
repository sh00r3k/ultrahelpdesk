"""OpenTelemetry wiring (F10): real spans, but INERT unless an OTLP endpoint is
configured. These tests assert the off-by-default contract — no provider is
installed, no instrumentation runs — so the suite needs no collector and stays
deterministic. The `settings.otel_endpoint` default is empty in tests/dev.
"""

from __future__ import annotations

import importlib

from fastapi import FastAPI
from opentelemetry import trace

from ultrahelpdesk import observability
from ultrahelpdesk.config import settings


def test_setup_tracing_is_noop_when_endpoint_unset(monkeypatch):
    """No endpoint -> no TracerProvider is installed and the app is untouched.

    The OTel API ships a default no-op provider until someone calls
    set_tracer_provider; setup_tracing must NOT call it when disabled, so the
    global provider stays the proxy/no-op default and the app carries no
    instrumentation flag.
    """
    monkeypatch.setattr(settings, "otel_endpoint", "")
    # Reset the module guard so this test exercises the real entry path.
    monkeypatch.setattr(observability, "_tracing_configured", False)

    before = trace.get_tracer_provider()
    app = FastAPI()
    observability.setup_tracing(app, settings)

    # Same provider object: nothing was installed.
    assert trace.get_tracer_provider() is before
    # FastAPIInstrumentor sets this flag; it must be absent when disabled.
    assert getattr(app, "_is_instrumented_by_opentelemetry", False) is False
    assert observability._tracing_configured is False


def test_graph_tracer_is_safe_noop_without_provider():
    """graph/llm hold module tracers obtained with no provider set; using them
    (start_as_current_span / set_attribute) must be a harmless no-op so node
    bodies run identically in tests."""
    from ultrahelpdesk import graph

    with graph.tracer.start_as_current_span("graph.test") as span:
        span.set_attribute("k", "v")  # no provider -> silently ignored
        assert span is not None


def test_app_imports_and_constructs_with_otel_off(monkeypatch):
    """Importing/constructing the FastAPI app with OTel off works end-to-end and
    installs no tracer provider (the lifespan calls setup_tracing, which
    self-disables)."""
    monkeypatch.setattr(settings, "otel_endpoint", "")
    before = trace.get_tracer_provider()

    from ultrahelpdesk import api

    importlib.reload(api)
    assert isinstance(api.app, FastAPI)
    # Module import alone must not install a provider (lifespan hasn't run, and
    # even when it does it self-disables with no endpoint).
    assert trace.get_tracer_provider() is before
