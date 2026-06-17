# ultrahelpdesk — Architecture

Spec for the thin, deep slice. Read `vision.md` first for scope.

## 1. The host-auth boundary (the one contract that matters)

ultrahelpdesk has **no login**. The host site authenticates its own user, then
mints a short-lived signed token and hands it to the widget. Every API call
carries that token; the backend verifies it and derives identity.

**Token = JWT, signed by the host with a per-tenant secret.**

```jsonc
// claims
{
  "iss": "demo",        // tenant id — which host minted this
  "sub": "user_8412",         // the host's id for this principal
  "role": "user",             // "user" | "manager"
  "name": "Alice",            // display only
  "exp": 1718300000           // short TTL (minutes)
}
```

- Each tenant is registered once with a shared HMAC secret (or a JWKS URL).
- Backend verifies signature + `exp`, then **trusts `role` and `iss`**.
- `tenant = iss`. All data access is filtered by it — no cross-tenant reads, ever.
- The widget never sees the secret; the host backend mints the token (server-side),
  the widget just presents it.

This is the entire trust model. It's what keeps scope narrow: no password reset,
no email verification, no session store.

## 2. Data model (3 tables, per-tenant)

```
Tenant      (id, name, hmac_secret, ai_mode, kb_namespace)
Ticket      (id, tenant_id, subject, status, opened_by, created_at, updated_at)
Message     (id, ticket_id, author_role, author_sub, body, is_ai, created_at)
```

- A **ticket is a chat thread**: messages in order, mixed user / ai / manager.
- `status`: `open → pending_human → resolved → closed`. (state machine below)
- `ai_mode` lives on the tenant → `off | draft_only | autoresolve` (`config.AIMode`).

### Ticket state machine

```
            user opens / sends message
                       │
                       ▼
   ┌──── open ─────────────────────────────────┐
   │   AI off        → stays open until manager  │
   │   draft_only    → AI drafts → pending_human │
   │   autoresolve   → AI answers:               │
   │        confident  → resolved                │
   │        not confident → pending_human        │
   └──────────────────┬──────────────────────────┘
                       ▼
              pending_human  ── manager replies ──▶ resolved
                       │                                  │
                       └──────── user reopens ◀───────────┘
                                                          ▼
                                              manager closes → closed
```

## 3. AI-mode branching (reuses the LangGraph graph)

The existing graph (`classify → guardrail → retrieve → resolve → escalate`) is the
AI first-responder. Tenant `ai_mode` decides what happens with its output:

| `ai_mode`     | On a new user message…                                                |
|---------------|------------------------------------------------------------------------|
| `off`         | Graph not invoked. Ticket sits `open` for a manager.                   |
| `draft_only`  | Graph runs; `resolution.answer` saved as a **draft** (not sent); ticket → `pending_human`. Manager edits/sends. |
| `autoresolve` | Graph runs; if `confident` → posted to user as an `is_ai` message, ticket → `resolved`; else → `pending_human`. |

`guardrail` blocking and `classification.needs_human` always force `pending_human`,
regardless of mode.

## 4. API surface

All endpoints require `Authorization: Bearer <host-token>`. Role gates noted.

| Method & path                         | Role    | Purpose                                  |
|---------------------------------------|---------|------------------------------------------|
| `POST /tickets`                       | user    | Open a ticket (first message)            |
| `GET  /tickets/mine`                  | user    | List own tickets                         |
| `POST /tickets/{id}/messages`         | user    | Send a message in own ticket             |
| `GET  /tickets`                       | manager | List **all** tenant tickets (filterable) |
| `POST /tickets/{id}/reply`            | manager | Reply (or send/edit an AI draft)         |
| `POST /tickets/{id}/close`            | manager | Close a ticket                           |
| `GET  /tickets/{id}/stream`           | both    | SSE: live messages for a ticket          |
| `GET  /widget/embed.js`               | public  | The embeddable widget loader             |
| `GET  /healthz`                       | public  | Liveness                                 |

Tenancy is enforced in one place (a dependency that resolves the verified token →
`(tenant, role, sub)` and scopes every query). A manager listing tickets can never
receive another tenant's rows.

## 5. Module map

```
src/ultrahelpdesk/
  config.py        # tenants, model tiers + pricing, AIMode
  auth.py          # verify host JWT → Principal(tenant, role, sub)   [TODO]
  schemas.py       # Pydantic contracts (Ticket, Message, Classification, ...)
  store/           # Postgres persistence (tenants, tickets, messages) [TODO]
  graph.py         # LangGraph AI first-responder (classify→…→escalate)
  orchestrator.py  # applies ai_mode to graph output → ticket transitions [TODO]
  llm.py           # Anthropic SDK wrapper + per-request cost accounting
  rag/             # ingest + retrieve (in-memory now, pgvector next)
  guardrails.py    # prompt-injection screening (OWASP LLM01)
  mcp/             # kb_search / ticket_lookup over MCP                 [TODO]
  observability.py # OpenTelemetry tracing (setup_tracing) + Langfuse;
                   #   per-node graph.* spans. OFF unless OTLP endpoint set.
  api.py           # FastAPI: the surface above
  widget/          # embed.js + minimal user & manager UIs              [TODO]
  eval/            # offline eval gate
  cli.py           # ingest | serve | eval
```

## 6. What's built vs next

- **Built:** AI graph (classify/guardrail/retrieve/resolve/escalate), cost
  accounting, in-memory retriever, guardrails, config + AIMode, unit tests.
- **Next (backend slice):** `auth.py` (token verify) → `store/` (Postgres) →
  `orchestrator.py` (ai_mode application) → the ticket/manager endpoints.
- **Then:** widget `embed.js`, SSE, pgvector, MCP, eval gate. (OTel tracing is
  now wired in `observability.py` — off unless an OTLP endpoint is configured.)
- **Last:** integrate into `demo`, then `example`.
