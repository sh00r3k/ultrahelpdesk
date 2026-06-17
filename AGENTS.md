<!-- AGENTS.md — the open, tool-neutral agent/contributor guide (agents.md). -->
# ultrahelpdesk — agent & contributor guide

An embeddable, **multi-tenant support-intelligence agent**: a LangGraph supervisor
(`classify → guardrail → retrieve → resolve → escalate`) over a per-tenant RAG
knowledge base, exposed as a FastAPI service, with cost accounting,
prompt-injection guardrails, and an offline eval gate. Built on the vendored
`agentkit` toolkit (`vendor/agentkit`).

**Public, open-source repo.** No real secrets, business identifiers, host IPs, or
real tenant names. Examples use generic tenants `acme` / `demo` and the gateway
`https://your-gateway.example.com/v1` (from env). `env.example` ships; `.env*` never does.

## Stack

Python 3.12 · FastAPI · **LangGraph-as-a-library** (`StateGraph`, embedded — not
the paid Server) · **SQLAlchemy Core + Alembic** over Postgres + pgvector
(psycopg3 driver) · Pydantic v2 · OpenAI-compatible LLM gateway via
`agentkit.LLMClient` · Ollama embeddings (`nomic-embed-text`, `vector(768)`) ·
optional OpenTelemetry / Langfuse (off by default) · Vite/React widget + staff SPA · **uv**.

## Setup & commands

```bash
uv sync                                    # install (agentkit is a path dep)
cp env.example .env                        # then set LLM_BASE_URL / JWT_SECRET / DATABASE_URL

uv run pytest -m "not pg"                  # fast default suite — zero infra (InMemoryStore + fakes)
uv run pytest -m pg                        # PgStore contract suite on REAL Postgres (see below)
uv run helpdesk serve                      # FastAPI app + bundled widget/staff SPA on :8000
uv run helpdesk eval                       # offline retrieval eval gate (recall@k / MRR, no LLM)

uv run ruff check src tests                # lint (broad ruleset)
uv run ruff format --check src tests       # format gate
uv run mypy src                            # types — STRICT, blocking in CI
uv run lint-imports                        # architecture gate (domain stays framework-free)
```

**Running the `-m pg` suite locally** needs a container runtime. With rootless
podman: `systemctl --user start podman.socket` then
`DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock TESTCONTAINERS_RYUK_DISABLED=true uv run pytest -m pg`.
CI runs it against a pgvector service. The default `-m "not pg"` run needs no DB / key / network.

Frontend: `cd frontend && npm ci && npm run build` (builds into `src/ultrahelpdesk/static/`, gitignored).

## Architecture & boundaries (ports-and-adapters)

- **The persistence seam is `src/ultrahelpdesk/store/base.py`** — a tenant-first
  async `Store` Protocol. `InMemoryStore` (tests/dev) and `PgStore` (SQLAlchemy
  Core; tables in `store/tables.py`) are interchangeable behind it. Web/graph code
  depends only on the Protocol.
- **`composition.py` is the ONLY module allowed to import the concrete stores**
  (`build_store`/`build_pg_store`/`seed_dev_tenant`). Enforced by an import-linter
  contract; the domain layer (`schemas.py`, `pricing.py`) stays framework-free.
- **LLM access goes through `agentkit.LLMClient`** (`llm.py`) — an OpenAI-compatible
  gateway with a per-request USD cost ceiling. No provider SDK or model name is
  hardcoded; cost is metered per call and summed/enforced in `graph.to_result`.

## Iron rules

1. **Tenant-first isolation.** Every `Store` method takes `tenant` first and filters
   by it; Postgres adds an RLS backstop. No cross-tenant read for a non-ops principal.
   The verified JWT `iss` is the tenant — never a client-supplied field.
2. **RAG context is untrusted (OWASP LLM01).** Retrieved KB text is sanitized
   (NFKC + strip zero-width/bidi/control) and screened for injection before it reaches
   the resolve prompt; a hit escalates to a human. Untrusted content is fenced in the
   prompt, never concatenated into the system message.
3. **`draft_only` never auto-sends.** The AI may write a draft; only an explicit
   operator action (or the gated `autoresolve` path) delivers a message to a user.
4. **Webhook ingest is HMAC-verified + idempotent**, upserting on `(tenant, source, external_id)`.
5. **Validated structured output only** — parse LLM output through a Pydantic model;
   never write half-parsed data. Errors are logged with context, never swallowed; no `print`.
6. **Secrets from env only** (`Settings(agentkit.BaseAgentSettings)`); never committed.
   `Tenant.hmac_secret` is never serialized into a response or log line.
7. **Decisions are recorded as ADRs** in `docs/adr/` (append-only); the data-layer
   choice is ADR-0006.

## Before committing — checklist

- [ ] `uv run pytest -m "not pg"` green; touched data-layer → `-m pg` green on real Postgres
- [ ] `ruff check` + `ruff format --check` clean; `mypy src` 0 (strict); `lint-imports` passes
- [ ] tenant scoping held; no untrusted text reaching a system prompt unfenced
- [ ] no secrets / business identifiers / `.env`; only `env.example`
- [ ] architectural change → an ADR (next `docs/adr/NNNN-*.md`)
