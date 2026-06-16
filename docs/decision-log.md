# Decision Log

Business/product decisions and pivots, newest first. Architecture-level decisions
live in `adr/`; this log is for scope and direction calls.

## 2026-06-13 — Initial scope locked

- **Product is an embeddable widget**, not a standalone support app. Host site
  owns identity; ultrahelpdesk verifies a signed token asserting `{tenant, role,
  subject}` and never runs its own login. (→ ADR-0001)
- **Roles are exactly two:** `user` (open ticket / chat in own threads) and
  `manager` (read + answer all tenant tickets). No other roles.
- **AI first-responder is per-tenant configurable** with three modes:
  `off` | `draft_only` | `autoresolve` (see `config.AIMode`). Product must work
  fully with AI `off`.
- **Integration targets (examples):** `demo` (a SaaS product with JWT auth —
  lowest friction) and `acme` (a second, differently-stacked product). Chosen to
  prove the host-auth contract against two different products.
- **Method:** spec-first. Vision → architecture → ADRs → code.

## 2026-06-13 — Stack & focus locked (do not reopen)

- **Orchestration: LangGraph (Python).** We *use* it as the engine — we do NOT
  build our own orchestrator (that was specker's red-ocean mistake). Node.js
  rejected: doesn't close the Python gap, no vacancy keyword match.
- **LLM: Anthropic API now** (Haiku/Sonnet via the SDK). Provider-agnostic by
  design (all calls go through an endpoint), so a local/self-hosted GPU
  (vLLM/Ollama, own or Vast.ai) is a one-line swap **later** — but explicitly NOT
  built now. No GPU/local-inference work in this slice.
- **No second fronts.** PM-bot, system/LLM monitoring, and any "we could also…"
  idea go to a backlog, not into this repo. One flagship, finished, before anything else.
- Focus = drive this to a running, demoable state.

## Renamed `deskgent` → `ultrahelpdesk` (2026-06-13)
Earlier scaffold was framed as a generic "AI support agent over RAG". Reframed to
the widget product above; the AI/RAG work survives as the optional AI layer.
