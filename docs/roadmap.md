# Roadmap

Tracked, ordered direction. "Wired" features live in the README feature table;
this file is the forward-looking plan and the home for the deferred cascades.

## Now (landed)

- LangGraph supervisor: `classify → guardrail → (retrieve → resolve | escalate)`.
- Multi-tenant `Store` Protocol with `InMemoryStore` + `PgStore`; Postgres RLS
  backstop (SEC-02).
- Host-token HS256 auth with per-tenant secrets and a separate ops token
  ([ADR-0001](adr/0001-host-token-auth.md)).
- Per-node model tiering + per-ticket cost budget with over-budget signalling
  ([ADR-0003](adr/0003-model-tiering.md)).
- Prompt-injection guardrail node + RAG spotlighting
  ([ADR-0004](adr/0004-guardrail-as-node.md)).
- Offline eval harness ([ADR-0005](adr/0005-offline-eval.md)).
- Supply chain: `uv.lock`, broad Ruff ruleset, coverage gate, import-linter,
  pre-commit, digest-pinned Docker base images.
- `mypy --strict` green across `src` (blocking CI gate); only untyped
  third-party deps carry per-module `ignore_missing_imports` overrides.
- **OpenTelemetry spans** — `observability.setup_tracing(app, settings)` wires a
  `TracerProvider` + OTLP/HTTP exporter, FastAPI + httpx auto-instrumentation,
  and per-node `graph.*` spans. INERT (no provider, no instrumentation) unless
  `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so the suite needs no collector.

## Next

- **SQLAlchemy Core data layer** ([ADR-0006](adr/0006-sqlalchemy-core-data-layer.md))
  — migrate raw psycopg3 behind the unchanged `Store` Protocol; move adapters
  under `adapters/`.
- **LLM-judge eval** — extend the eval harness with a CI-safe answer-relevance
  judge ([ADR-0005](adr/0005-offline-eval.md)).
- **Mutation testing** (mutmut) — nightly/manual spot-check of guardrails,
  auth, orchestrator, and store filters.

## Explicitly out of scope (see docs/backlog.md)

- MCP server, PM-bot, system/LLM monitoring, GPU/local-inference work.
