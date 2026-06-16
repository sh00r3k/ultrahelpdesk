# ultrahelpdesk

> Production-shaped **multi-agent support helpdesk**: a LangGraph orchestrator routes
> tickets across specialist agents (classify → retrieve → resolve → escalate), grounded
> in a RAG knowledge base over your docs, exposed over **REST + MCP**, with per-request
> **cost tracking**, **OpenTelemetry** tracing, prompt-injection **guardrails**, and an
> offline **eval** harness.

**Status:** thin-slice baseline (orchestration + RAG + cost tracking wired; MCP / eval / web UI in progress).
**Stack:** Python 3.12+ · FastAPI · LangGraph · Anthropic SDK / OpenAI-compatible gateway · pgvector (Postgres) · Pydantic v2 · OpenTelemetry.

---

## Why this exists

A support agent is the smallest task that legitimately needs the *whole* agentic stack:
orchestration, retrieval, tool use, structured output, guardrails, evaluation, and
cost control. This repo implements each as a first-class module rather than a demo
script — the goal is a system you could put in front of real tickets.

## Architecture

```
                         ┌──────────── REST  (FastAPI) ────────────┐
        ticket ─────────▶│              MCP server                 │──────▶ answer + trace
                         └──────────────────┬──────────────────────┘
                                            ▼
                         ┌──────────  LangGraph supervisor  ───────┐
                         │  routes by state, enforces guardrails    │
                         └───┬───────────┬───────────┬─────────────┘
            classify ◀───────┘           │           └───────▶ escalate (human handoff)
         (Haiku, cheap)                  ▼
                                  retrieve (RAG / pgvector)
                                         │
                                         ▼
                                  resolve (Sonnet, grounded answer + citations)
```

**Specialist nodes** (orchestrator/specialist pattern):

| Node       | Model            | Responsibility                                                    |
|------------|------------------|-------------------------------------------------------------------|
| `classify` | `claude-haiku-4-5` | Category, urgency, language — cheap structured output             |
| `retrieve` | — (embeddings)   | pgvector similarity search over the KB, retrieval validation      |
| `resolve`  | `claude-sonnet-4-6`| Grounded answer with citations; refuses if context insufficient |
| `escalate` | `claude-haiku-4-5` | Human-handoff summary when confidence/coverage is too low         |

Opus (`claude-opus-4-8`) is reserved for an optional high-stakes tier (see ADR-0003).

## Cross-cutting concerns (each its own module)

- **`llm/`** — Anthropic SDK wrapper; adaptive thinking; **per-request token + USD cost** accounting.
- **`rag/`** — PDF ingest (PyMuPDF) → chunking → pgvector; retrieval + validation.
- **`mcp/`** — exposes `kb_search` / `ticket_lookup` tools over Model Context Protocol.
- **`guardrails/`** — OWASP-LLM-Top-10 prompt-injection screening before resolve.
- **`obs/`** — OpenTelemetry spans across every node; trace = one ticket.
- **`eval/`** — golden dataset + offline scoring (answer relevance, retrieval hit, refusal correctness), runs in CI.

## Documentation

Spec-driven: design lives ahead of code.

| File | About |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Modules, data flow, state shape |
| [`docs/adr/`](docs/adr/) | Architecture Decision Records (model tiering, RAG store, guardrails) |
| [`docs/roadmap.md`](docs/roadmap.md) | Phased delivery |

## Quick start

```bash
uv sync                       # from the repo root
cp env.example .env           # set LLM_BASE_URL / LLM_API_KEY (or ANTHROPIC_API_KEY)
helpdesk ingest ./docs/kb     # build the knowledge base
helpdesk serve                # REST on :8000, MCP on :8000/mcp
helpdesk eval                 # run the offline eval suite
```

## License

MIT
