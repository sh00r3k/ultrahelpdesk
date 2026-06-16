"""Langfuse tracing is purely additive instrumentation.

PRIMARY path (this stack: langchain-core 1.x): the langfuse.openai wrapper in
`llm.py`. Disabled (the default — tests/dev never set LANGFUSE_ENABLED): the
plain `openai.OpenAI` client is built and NO langfuse extras are passed, so
behaviour is byte-for-byte unchanged. Enabled: `llm.client()` is built from
`langfuse.openai.OpenAI` and every parse call carries langfuse metadata/tags so
the call is traced — no langchain needed.

DEMOTED fallback path: the langfuse.callback CallbackHandler (it no-ops on the
modern stack). Its disabled=>None / enabled=>handler wiring is still asserted
below via a monkeypatched fake module so the guarded fallback keeps working.
"""

from __future__ import annotations

import sys
import types

import openai
from ultrahelpdesk import analysis as _analysis
from ultrahelpdesk import llm as _llm
from ultrahelpdesk import observability
from ultrahelpdesk.config import settings

# Capture the REAL _default_invoke at import time: another test module
# (test_admin_intel) reassigns analysis._default_invoke at module/function scope
# without restoring it, so by the time our test runs the attribute may be a
# 1-arg fake. We hold the genuine builder here to test the real wrapper.
_REAL_DEFAULT_INVOKE = _analysis._default_invoke


def _install_fake_langfuse_callback(monkeypatch, handler_cls):
    """Inject a fake `langfuse.callback` module exposing `handler_cls` as
    CallbackHandler, so these tests run with or without the real SDK / langchain
    installed (langfuse 2.x's real callback import requires langchain)."""
    pkg = types.ModuleType("langfuse")
    sub = types.ModuleType("langfuse.callback")
    sub.CallbackHandler = handler_cls
    pkg.callback = sub
    monkeypatch.setitem(sys.modules, "langfuse", pkg)
    monkeypatch.setitem(sys.modules, "langfuse.callback", sub)
    return pkg


# --- callback_handler / run_config: the disabled (default) path -----------


def test_disabled_builds_no_handler():
    # Default: langfuse_enabled is False -> no handler, empty run config.
    assert settings.langfuse_enabled is False
    assert observability.callback_handler(tenant="acme", ticket_id="t1") is None
    assert observability.run_config(tenant="acme", ticket_id="t1") == {}


def test_enabled_builds_handler_and_config(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_enabled", True)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-test")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-test")

    captured: dict = {}

    class FakeHandler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    _install_fake_langfuse_callback(monkeypatch, FakeHandler)

    cfg = observability.run_config(tenant="acme", ticket_id="t1", run_name="live-ticket")
    assert "callbacks" in cfg
    assert len(cfg["callbacks"]) == 1
    assert isinstance(cfg["callbacks"][0], FakeHandler)
    # metadata/tags carry the agent + tenant + ticket_id so traces are findable.
    assert captured["host"] == settings.langfuse_host
    assert captured["public_key"] == "pk-test"
    assert captured["metadata"]["agent"] == "ultrahelpdesk"
    assert captured["metadata"]["tenant"] == "acme"
    assert captured["metadata"]["ticket_id"] == "t1"
    assert "tenant:acme" in captured["tags"]


def test_handler_init_failure_degrades_to_none(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_enabled", True)

    class Boom:
        def __init__(self, **kwargs):
            raise RuntimeError("unreachable langfuse")

    _install_fake_langfuse_callback(monkeypatch, Boom)
    # A bad handler must never break a run — degrade to no tracing.
    assert observability.callback_handler(tenant="acme") is None
    assert observability.run_config(tenant="acme") == {}


# --- live get_invoke path attaches a callback when enabled ----------------


def test_get_invoke_passes_callback_into_graph_invoke(monkeypatch):
    """The live widget invoke (api.get_invoke) carries the callback in the graph
    config when enabled, and an empty config when disabled."""
    from ultrahelpdesk import api
    from ultrahelpdesk.schemas import Principal, Role, Tenant
    from ultrahelpdesk.store import InMemoryStore

    s = InMemoryStore()
    s.add_tenant(Tenant(id="acme", name="Acme", hmac_secret="x" * 40))
    principal = Principal(sub="u1", tenant="acme", role=Role.user)

    seen_config: dict = {}

    class FakeGraph:
        def invoke(self, state, config=None):
            seen_config["config"] = config

            return {"ticket_id": state["ticket_id"]}

    # Avoid building a real graph / retriever.
    monkeypatch.setattr(api, "build_graph", lambda retriever: FakeGraph())
    monkeypatch.setattr("ultrahelpdesk.rag.pg_retriever.tenant_retriever", lambda *a, **k: object())
    monkeypatch.setattr(api, "to_result", lambda final: final)

    # Enabled -> callback attached.
    monkeypatch.setattr(settings, "langfuse_enabled", True)
    fake_handler = object()
    monkeypatch.setattr(observability, "callback_handler", lambda **kw: fake_handler)
    invoke = api.get_invoke(s=s, principal=principal)
    invoke("hello")
    assert seen_config["config"]["callbacks"] == [fake_handler]

    # Disabled -> empty config, no callbacks.
    seen_config.clear()
    monkeypatch.setattr(settings, "langfuse_enabled", False)
    monkeypatch.setattr(observability, "callback_handler", lambda **kw: None)
    invoke2 = api.get_invoke(s=s, principal=principal)
    invoke2("hello")
    assert seen_config["config"] == {}


# --- analysis batch default invoke attaches a callback when enabled -------


def test_analysis_default_invoke_passes_callback(monkeypatch):
    from ultrahelpdesk.schemas import (
        Category,
        Classification,
        Resolution,
        TicketResult,
        Urgency,
    )

    seen: dict = {}

    class FakeGraph:
        def invoke(self, state, config=None):
            seen["config"] = config
            seen["state"] = state
            return {}

    monkeypatch.setattr("ultrahelpdesk.graph.build_graph", lambda retriever: FakeGraph())
    monkeypatch.setattr(
        "ultrahelpdesk.graph.to_result",
        lambda final: TicketResult(
            ticket_id="x",
            classification=Classification(
                category=Category.technical,
                urgency=Urgency.high,
                language="en",
                needs_human=False,
            ),
            resolution=Resolution(answer="ok", confident=True),
        ),
    )

    monkeypatch.setattr(settings, "langfuse_enabled", True)
    sentinel = object()
    monkeypatch.setattr(observability, "callback_handler", lambda **kw: sentinel)

    invoke = _REAL_DEFAULT_INVOKE(retriever=object(), tenant="acme")
    invoke("some ticket text", "tkt_42")
    assert seen["state"]["ticket_id"] == "tkt_42"
    assert seen["config"]["callbacks"] == [sentinel]


# --- insights LLM wrap: disabled passes through, enabled traces -----------


def test_trace_insights_llm_disabled_is_identity():
    def llm(system, user):
        return ("RESULT", system, user)

    assert observability.trace_insights_llm(llm, tenant="acme") is llm


def test_trace_insights_llm_enabled_wraps_and_traces(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_enabled", True)

    calls: dict = {}

    class FakeTrace:
        def update(self, **kw):
            calls.setdefault("update", []).append(kw)

    class FakeLangfuse:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def trace(self, **kwargs):
            calls["trace"] = kwargs
            return FakeTrace()

        def flush(self):
            calls["flushed"] = True

    pkg = types.ModuleType("langfuse")
    pkg.Langfuse = FakeLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", pkg)

    def llm(system, user):
        return f"answer:{user}"

    wrapped = observability.trace_insights_llm(llm, tenant="acme")
    assert wrapped is not llm
    out = wrapped("SYS", "USR")
    assert out == "answer:USR"
    assert calls["trace"]["name"] == "insights-llm"
    assert calls["trace"]["metadata"]["tenant"] == "acme"
    assert calls.get("flushed") is True


# --- PRIMARY path: the langfuse.openai wrapper in llm.py ------------------


def _reset_llm_client():
    _llm._client = None


def test_llm_openai_class_disabled_is_plain_sdk(monkeypatch):
    # Default: langfuse off -> the plain openai.OpenAI class is selected.
    monkeypatch.setattr(settings, "langfuse_enabled", False)
    assert _llm._openai_class() is openai.OpenAI
    # No langfuse extras are attached to a call when disabled.
    assert _llm._trace_kwargs() == {}


def test_llm_client_disabled_builds_plain_client(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_enabled", False)
    _reset_llm_client()
    try:
        c = _llm.client()
        # The plain SDK client is an openai.OpenAI, NOT the langfuse subclass.
        assert isinstance(c, openai.OpenAI)
        assert type(c).__module__.startswith("openai")
    finally:
        _reset_llm_client()


def test_llm_client_enabled_uses_langfuse_openai(monkeypatch):
    # Enabled -> the client class comes from langfuse.openai and the call kwargs
    # carry the agent metadata/tags so every chat/parse call is traced.
    monkeypatch.setattr(settings, "langfuse_enabled", True)

    captured: dict = {}

    class FakeLangfuseOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

    fake_mod = types.ModuleType("langfuse.openai")
    fake_mod.OpenAI = FakeLangfuseOpenAI
    monkeypatch.setitem(sys.modules, "langfuse.openai", fake_mod)

    _reset_llm_client()
    try:
        assert _llm._openai_class() is FakeLangfuseOpenAI
        c = _llm.client()
        assert isinstance(c, FakeLangfuseOpenAI)
        kw = _llm._trace_kwargs()
        assert kw["metadata"]["agent"] == "ultrahelpdesk"
        assert "ultrahelpdesk" in kw["tags"]
    finally:
        _reset_llm_client()


def test_llm_enabled_degrades_to_plain_when_langfuse_openai_missing(monkeypatch):
    # Enabled but the langfuse.openai integration import fails -> degrade to the
    # plain SDK (no crash). We simulate the import failure by inserting a broken
    # module whose attribute access raises on `OpenAI`.
    monkeypatch.setattr(settings, "langfuse_enabled", True)

    broken = types.ModuleType("langfuse.openai")

    def _raise(_name):
        raise ImportError("incompatible langfuse.openai")

    broken.__getattr__ = _raise  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langfuse.openai", broken)

    assert _llm._openai_class() is openai.OpenAI
