# ultrahelpdesk

> An embeddable, multi-tenant **support-intelligence agent** — a LangGraph supervisor that classifies, retrieves, resolves, and escalates support tickets over a per-tenant RAG knowledge base, with cost accounting, prompt-injection guardrails, and an offline eval harness.

<!-- BADGES: replace OWNER/REPO once the public repo URL is final. The CI badge points at the existing .github/workflows/ci.yml. -->
[![CI](https://img.shields.io/github/actions/workflow/status/OWNER/ultrahelpdesk/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](../../actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Quick Start** · **Features** · **Architecture** · **Docs**

<!-- HERO MEDIA: add a GIF of the chat widget answering a ticket + the staff panel here.
     Recommended: docs/media/demo.gif (≤ ~5 MB, looped, ~10–15 s). Recruiters scan the
     top of the README first — this is the single highest-value visual to supply. -->
<!-- ![ultrahelpdesk demo](docs/media/demo.gif) -->

---

## Why this exists

Most "AI helpdesk" demos are a single prompt wrapped in a chat box. **ultrahelpdesk** is the opposite: a production-*shaped* reference implementation that takes the boring-but-hard parts seriously — multi-tenant isolation, host-owned identity, cost ceilings per ticket, prompt-injection screening, realtime streaming, and a typed contract boundary between the web layer and the data layer.

It ships as an **embeddable widget**, not a standalone app. The host site owns user identity and mints a short-lived, signed per-tenant token; ultrahelpdesk never runs its own login, never stores host credentials, and never lets one tenant see another's data. Two roles only: `user` (asks) and `manager` (triages). Each tenant chooses an AI mode — `off`, `draft_only`, or `autoresolve`.

This is a **portfolio / OSS** project: the goal is to demonstrate engineering judgment (clear boundaries, typed contracts, tests, ADRs, honest docs) on a realistic problem, not to be a turnkey SaaS.

---

## 60-second quickstart

> No Postgres and no API key required to run the test suite — it uses an in-memory store, a fake LLM invoke, and in-test JWTs.

```bash
# 1. Install (agentkit is vendored at vendor/agentkit; uv resolves it via tool.uv.sources)
uv sync --locked --group dev    # reproducible from the committed uv.lock

# 2. Configure (copy the example env — note the filename is env.example, intentionally)
cp env.example .env   # then edit LLM_BASE_URL / LLM_API_KEY / JWT_SECRET as needed

# 3. Run the test suite (zero infra: InMemoryStore + fake invoke + HS256 test tokens)
uv run pytest -q

# 4. Boot the API + bundled widget/staff SPA on http://0.0.0.0:8000
uv run helpdesk serve            # health: GET /healthz · readiness: GET /readyz
```

Then open `http://localhost:8000/widget/` (chat widget) or `http://localhost:8000/staff/` (staff panel). The embeddable snippet is served from `http://localhost:8000/widget/embed.js`.

<details>
<summary><b>More CLI commands</b> (real subcommands from <code>helpdesk</code>)</summary>

```bash
helpdesk tenant add                       # provision a tenant (sync psycopg connection)
helpdesk ingest <path>                     # ingest documents
helpdesk kb-ingest --tenant acme --file kb.pdf   # ingest a KB file for a tenant
helpdesk eval                              # offline eval gate (see note in Testing & eval)
helpdesk analyze --tenant acme             # run the analysis pass over a tenant's tickets
helpdesk insights --tenant acme --period 30      # roll analysis up into a support report
helpdesk backfill acme --source-dsn <dsn>  # backfill tickets from a product DB
```

</details>

<details>
<summary><b>Docker</b></summary>

```bash
docker build -t ultrahelpdesk .   # multi-stage: node:20 builds the Vite SPA, then python:3.12-slim
docker run -p 8000:8000 ultrahelpdesk   # CMD `helpdesk serve`; HEALTHCHECK on /healthz
```

</details>

> **Note:** `helpdesk serve` currently hardcodes `0.0.0.0:8000` and does not yet read the `HOST`/`PORT` env vars from `env.example` (tracked as a known issue).

---

## Features

| Capability | What it does | Status |
| --- | --- | --- |
| **LangGraph supervisor** | `classify → guardrail → (retrieve → resolve \| escalate)`, conditional routing, per-ticket budget enforced at `to_result` | ✅ Wired |
| **Multi-tenant Store Protocol** | Tenant-first async `Store` protocol with `InMemoryStore` + `PgStore`; every method filters by tenant | ✅ Wired |
| **Host-token auth** | HS256 per-tenant JWT (`iss=tenant`, `sub`, `role`, `exp`); role + tenant gates on every route; separate ops token for cross-tenant `/admin/*` | ✅ Wired |
| **Per-request cost accounting** | `CostRecord` summed per ticket against a configurable max-cost ceiling | ✅ Wired |
| **Prompt-injection guardrails** | Regex screen (OWASP LLM01) as a graph node before retrieval | ✅ Wired |
| **RAG over pgvector** | `InMemoryRetriever` (dev/test) + `PgVectorRetriever` (tenant-scoped); JSON/markdown KB ingest; Ollama embeddings (768-dim) | ✅ Wired (`use_pgvector` flag) |
| **Support-intelligence pipeline** | Webhook HMAC ingest + backfill → `analyze` → `insights` → `SupportReport`; APScheduler daily batch | ✅ Wired |
| **Realtime** | SSE streams for the widget (`/tickets/{id}/stream`) and staff panel (`/staff/stream`) | ✅ Wired |
| **Frontend** | React 18 + Vite 5 + Tailwind 3 SPA (chat widget + staff panel), built in Docker/CI | ✅ Wired |
| **Observability** | Langfuse v2 callback handler (OFF by default) | ✅ Optional |
| **OpenTelemetry spans** | TracerProvider + OTLP/HTTP exporter, FastAPI + httpx auto-instrumentation, per-node graph spans; INERT unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set | ✅ Wired (off by default) |
| **MCP server** (`kb_search` / `ticket_lookup`) | Expose KB + ticket tools over Model Context Protocol | 🚧 Planned (dep removed until built — see docs/backlog.md) |
| **SQLAlchemy Core data layer** | Migrate raw psycopg3 SQL → SQLAlchemy Core query builder behind the same Store Protocol | 🚧 Planned direction |

---

## Architecture at a glance

```mermaid
flowchart TB
    subgraph host["Host site (owns identity)"]
        widget["embed.js widget"]
        staff["staff panel"]
    end

    host -->|"signed per-tenant JWT (iss=tenant, role, exp)"| api

    subgraph app["FastAPI app (ultrahelpdesk)"]
        api["API surface<br/>auth · role/tenant gates · SSE · /healthz /readyz /metrics"]
        graph["LangGraph supervisor"]
        store["Store Protocol<br/>(tenant-first, async)"]
        sched["APScheduler<br/>daily batch"]
    end

    api --> graph
    api --> store
    sched --> store

    subgraph nodes["Graph nodes"]
        classify["classify"] --> guardrail["guardrail<br/>(prompt-injection)"]
        guardrail -->|safe| retrieve["retrieve (RAG)"]
        guardrail -->|unsafe| escalate["escalate"]
        retrieve --> resolve["resolve"]
        resolve -->|needs human| escalate
        resolve -->|answered| done["to_result<br/>(sum CostRecord, enforce budget)"]
    end

    graph --- nodes

    store -->|dev/test| mem[("InMemoryStore")]
    store -->|prod/staging| pg[("PgStore<br/>raw psycopg3 async pool")]
    retrieve --> rag[("pgvector RAG<br/>Ollama embeddings")]
    graph -->|OpenAI-compatible gateway| llm["agentkit.LLMClient"]
```

**Boundaries that matter:**
- **Identity is the host's job.** ultrahelpdesk verifies a signed token; it has no login, no user DB, no password storage.
- **Tenant is the spine.** `tenant = iss` from the JWT filters every store call. Cross-tenant `/admin/*` requires a separate fleet ops token.
- **The Store Protocol is the seam.** Web/graph code depends only on `store/base.py`; `InMemoryStore` and `PgStore` are interchangeable implementations. (This is exactly the seam the SQLAlchemy-Core migration slots behind.)
- **Built on `agentkit`** (vendored at `vendor/agentkit`): config (`BaseAgentSettings`), logging, ops-auth, the LLM client, metrics, and the async pg pool.

---

# Engineer deep-dive

## The LangGraph node table

The graph is a `StateGraph` with conditional edges (`route_after_guardrail`, `route_after_resolve`).

| Node | Role | Intended model tier | Notes |
| --- | --- | --- | --- |
| `classify` | Categorize + score urgency of the incoming message | `claude-haiku-4-5` (tier: HAIKU) | Produces a typed `Classification` |
| `guardrail` | Regex prompt-injection screen (OWASP LLM01, 5 patterns) | — (no LLM) | Unsafe → route straight to escalate |
| `retrieve` | RAG over the tenant's KB (top-k, pgvector or in-memory) | — (retrieval) | `rag_top_k=4` by default |
| `resolve` | Draft a grounded resolution from retrieved context | `claude-sonnet-4-6` (tier: SONNET) | Returns a typed `Resolution` |
| `escalate` | Hand off to a human (`pending_human`) | `claude-haiku-4-5` (tier: HAIKU) | Reserved tier `claude-opus-4-8` (OPUS) for future hard cases |
| `to_result` | Sum `CostRecord`s, enforce per-ticket budget | — | Assembles the final `TicketResult` |

> **Honest note on models:** the per-node tier mapping above is the *intended* design. In the current code, `config.py` collapses **all** tiers (`HAIKU`/`SONNET`/`OPUS`) onto a single OpenAI-compatible gateway model (`claude-sonnet`) priced at $3 / $15 per Mtok input/output. The distinct Claude model ids (`claude-haiku-4-5`, `claude-sonnet-4-6`, `claude-opus-4-8`) are the target routing once tiered models are enabled. LLM calls go through `agentkit.LLMClient` (an OpenAI-compatible gateway with a structured-parse helper), **not** the Anthropic SDK directly — the `anthropic` dependency is a legacy credential fallback only.

## Cost & observability

- **Cost accounting:** every LLM call emits a `CostRecord`; `to_result` sums them and enforces `ultrahelpdesk_max_cost_per_ticket` (default `$0.05`). A separate global `llm_max_cost_usd` ceiling (default `$1.0`, raised above agentkit's `$0.10`) guards a single invocation.
- **Tracing:** `observability.py` builds a Langfuse v2 `CallbackHandler` and a `run_config()`. **Off by default** — enable with `LANGFUSE_ENABLED=true` plus host/public/secret keys.
- **Metrics:** in-process counters exposed at `GET /metrics.json`.
- **OpenTelemetry:** `observability.setup_tracing(app, settings)` (called once in the FastAPI lifespan) installs a `TracerProvider` (`service.name=ultrahelpdesk`) with a `BatchSpanProcessor` → OTLP/HTTP exporter, auto-instruments FastAPI (excluding `healthz`/`readyz`/`metrics.json`) and the httpx client fronting the LLM gateway, and the graph emits a span per node (`graph.classify|guardrail|retrieve|resolve|escalate`) with useful attributes (category/urgency, blocked, chunk_count, confident/confidence/context_injection, total_cost_usd/over_budget). **Off by default** — fully INERT (no provider, no instrumentation) unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so the test suite needs no collector.

## Security & multi-tenancy

- **Two token kinds:** per-tenant **host tokens** (HS256, `verify_host_token → Principal`, `iss=tenant`) gate user/manager routes via `current_principal` + `require_role`; a distinct **ops/fleet token** (`ops_guard`) gates cross-tenant `/admin/*`.
- **Tenant isolation:** the `Store` protocol is tenant-first — every method takes `tenant` as its first argument and must filter by it. There is no API path that reads across tenants without the ops token.
- **Webhook ingest** is HMAC-gated (`verify_signature` / `ingest_webhook`) at `/webhook/tickets/{tenant}`.
- **Prompt-injection** screening runs as a graph node before any retrieval, mapping to OWASP LLM Top-10 (LLM01).
- **Ticket state machine** (`open → pending_human → resolved → closed`) is enforced by `assert_transition` in the orchestrator; AI mode (`off` / `draft_only` / `autoresolve`) gates which transitions the AI may drive.

## Testing & eval

- **Zero-infra by design.** `303` test functions across `25` files run with no Postgres and no API key: `InMemoryStore` replaces Postgres, the orchestrator gets a fake async `invoke` returning a canned `TicketResult`, FastAPI `TestClient` uses `dependency_overrides`, and host tokens are minted in-test with `jwt.encode(HS256)`. The single `PgStore` test is `skipif` on `DATABASE_URL` reachability.

  ```bash
  uv run pytest -q   # pytest 8.3 + pytest-asyncio (asyncio_mode=auto) + asgi-lifespan
  ```

- **Coverage** spans api, auth/security (tenancy, role gates, state machine), store, orchestrator, KB/RAG, resolve-grounding, analysis/insights, scheduler, Langfuse tracing, SSE, stats, static SPA, admin tickets/intel, ingest, and events.

- **Offline eval gate:** `eval/run.py` exists as an offline scorer, but there is **no `golden.jsonl` in the repo yet**, so `helpdesk eval` currently no-ops (`"no golden set; nothing to score"` → exit `0`). Eval is not yet invoked in CI. Supplying a golden set is the unlock here.

- **CI** (`.github/workflows/ci.yml`): `backend` job runs `ruff check` → `ruff format --check` → `mypy src || true` (non-blocking today) → `pytest`. `frontend` job runs `npm ci && npm run build` in `frontend/`.

## Tooling & the road to strict

Decided end-state vs. current reality (kept honest on purpose):

| Concern | Current | Decided direction |
| --- | --- | --- |
| Lint/format | Ruff (line-length 100, broad ruleset `E,F,I,B,UP,S,ASYNC,SIM,PTH,RUF`), wired into pre-commit | mypy-strict the remaining gap |
| Types | mypy 1.13, lenient + `\|\| true` in CI | **mypy strict**, blocking |
| Pre-commit | Ruff (lint+format) + mypy + import-linter + gitleaks (`.pre-commit-config.yaml`) | — |
| Data layer | raw psycopg3, parameterized SQL, `AsyncConnectionPool` | **SQLAlchemy Core** (query builder, *not* the ORM) behind the unchanged Store Protocol |

The SQLAlchemy-Core migration is intentionally scoped to live **behind `store/base.py`** so the web/graph layers don't change — the Protocol seam is what makes the swap safe.

## Configuration

Settings extend `agentkit.BaseAgentSettings` (`config.py`). Copy `env.example` → `.env`. Key groups: chat LLM (`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_MAX_TOKENS` / `LLM_MAX_COST_USD`), embeddings (`EMBED_BASE_URL` / `EMBED_API_KEY` / `EMBED_MODEL`, Ollama `nomic-embed-text`, 768-dim), `JWT_SECRET` (+ optional `JWT_AUDIENCE`), `DATABASE_URL` for the store, and observability (`LANGFUSE_*`, `OTEL_EXPORTER_OTLP_ENDPOINT`).

> **Gotcha:** the store reads `DATABASE_URL` / `db_dsn` (default `postgresql://ultrahelpdesk:ultrahelpdesk@localhost:5432/ultrahelpdesk`) — **not** the `POSTGRES_*` vars in `env.example`. Set `DATABASE_URL` for the data layer. The app switches `InMemoryStore → PgStore` only when `app_env` is `production` / `prod` / `staging`.

## Project layout

```
src/ultrahelpdesk/
├── api.py            # FastAPI surface: tickets, /admin/*, webhooks, SSE, SPA, /healthz /readyz /metrics
├── cli.py            # argparse CLI (serve, tenant add, ingest, kb-ingest, eval, analyze, insights, backfill)
├── config.py         # Settings(BaseAgentSettings), AIMode, ModelTier, NODE_TIERS
├── schemas.py        # Pydantic contracts (Ticket, Message, Principal, Resolution, CostRecord, SupportReport, …)
├── graph.py          # LangGraph StateGraph + routing + to_result budget
├── orchestrator.py   # decide() / handle_user_message / state-machine assert_transition
├── llm.py            # agentkit.LLMClient wrapper (parse_structured)
├── guardrails.py     # regex prompt-injection screen() (OWASP LLM01)
├── store/
│   ├── base.py       # Store Protocol (tenant-first, async)  ← the seam
│   ├── memory.py     # InMemoryStore
│   └── pg.py         # PgStore (raw psycopg3 async pool, parameterized SQL)
├── rag/              # retriever.py · pg_retriever.py · chunk.py
├── observability.py  # Langfuse v2 handler (off by default)
├── ingest.py · kb_ingest.py · embeddings.py · analysis.py · insights.py · stats.py
├── scheduler.py      # APScheduler daily analyze → insights
├── pgsource.py · events.py · metrics.py · auth.py · widget.py
└── eval/run.py       # offline eval scorer (needs a golden.jsonl)

frontend/             # React 18 + Vite 5 + Tailwind 3 SPA (built into src/ultrahelpdesk/static)
docs/                 # vision.md · architecture.md · decision-log.md · backlog.md
vendor/agentkit/      # vendored fleet toolkit (config, auth, LLM client, db pool, metrics)
```

## Docs & decisions

- [docs/vision.md](docs/vision.md) — what this is (embeddable widget, not an app) and the hard scope boundaries.
- [docs/architecture.md](docs/architecture.md) — host-auth JWT boundary, the 3-table data model, the ticket state machine, the API surface. *(Partly stale: it lists `mcp/`, `obs/` as TODO; `store/`, `auth.py`, `orchestrator.py` now exist, while `mcp/`/`obs/` are still unbuilt.)*
- [docs/decision-log.md](docs/decision-log.md) — business/scope pivots (widget-not-app, two roles, use LangGraph rather than a homemade orchestrator, provider-agnostic-later).
- [docs/backlog.md](docs/backlog.md) — deliberately parked ideas, to prevent second fronts.

- [docs/adr/](docs/adr/) — Architecture Decision Records (ADR-0001..0006): host-token auth, retriever protocol, model-tiering, guardrail-as-node, offline eval, SQLAlchemy-Core direction.
- [docs/roadmap.md](docs/roadmap.md) — landed vs. next (mypy-strict, OTel spans, SQLAlchemy-Core, LLM-judge eval, mutation testing).

## License

[Apache-2.0](LICENSE).
