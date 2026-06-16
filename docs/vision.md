# ultrahelpdesk — Vision & Scope

## One sentence

An **embeddable helpdesk widget** you drop onto any website: the host site
authenticates the visitor and tells ultrahelpdesk who they are — an end **user**
or a **manager** — and the widget then lets users open tickets / chat, and lets
managers answer every ticket for that site.

## The whole product, narrowly

```
   Host website (already has its own login)
        │  issues a signed identity token (user | manager)
        ▼
   ┌──────────────  ultrahelpdesk widget (embed.js)  ──────────────┐
   │                                                                │
   │   role=user                         role=manager               │
   │   ─────────                         ────────────                │
   │   • open a ticket                   • see all tickets (this     │
   │   • chat in a ticket thread           site's tenant)            │
   │                                     • reply to any ticket       │
   └────────────────────────────┬───────────────────────────────────┘
                                 ▼
                    ultrahelpdesk backend (FastAPI)
                    • verifies the host token, derives role + tenant
                    • stores tickets & messages (per tenant)
                    • streams new messages (SSE/WebSocket)
                    • [optional] AI first-responder drafts/answers,
                      escalates to the manager queue when unsure
```

## Who does what

| Actor   | Can                                                                 |
|---------|---------------------------------------------------------------------|
| **User**    | Open a ticket; send messages in their own ticket threads; read replies. |
| **Manager** | List/read **all** tickets for their tenant; reply to any; close tickets. |
| **Host site** | Authenticate the person and mint a token asserting `{tenant, role, subject}`. ultrahelpdesk never runs its own login. |

## Hard scope boundaries (what we deliberately do NOT build)

- **No own auth / user database.** The host site is the identity provider. We
  verify a signed token and trust the asserted `role` + `tenant`. (See ADR-0001.)
- **No multi-channel** (email, Telegram, voice). Web widget only.
- **No CRM, no billing, no analytics dashboards.** Tickets + chat + manager reply. That's it.
- **No cross-tenant anything.** A manager sees only their tenant's tickets.

## The AI layer (the deep part)

A ticket is a chat thread. When a user sends a message, an **AI first-responder**
(LangGraph: classify → retrieve from the tenant's KB → resolve with citations →
escalate) may answer directly or hand off to the manager queue when it is not
confident or the request needs a human. Managers can always take over a thread.

This layer is **per-tenant toggleable** and is where the engineering depth lives:
orchestration, RAG, structured output, cost-per-ticket tracking, prompt-injection
guardrails, observability, and an offline eval suite. The product still works with
AI off (pure human helpdesk) — AI is an accelerator, not a dependency.

## Definition of done (quality bar — "done deeply")

- Spec-first: this doc + architecture + ADRs precede code.
- Typed contracts (Pydantic) between every layer.
- Tests: unit (pure logic) + integration (graph end-to-end on a golden set) + API.
- Offline eval gate in CI for the AI layer.
- One-line embed; verified working inside **two real host projects**.

## Integrations (proof it embeds)

The helpdesk ships as `embed.js` + a token-issuing helper. A host product
integrates it to prove the host-auth contract and the widget end-to-end. Two
illustrative example tenants:

1. **demo** — a SaaS product with email/JWT auth. Tenant = the product brand;
   users = paying customers; manager = support. Lowest-friction host: mint the
   helpdesk token from the existing JWT session.
2. **acme** — a second, differently-stacked product. Tenant = the service; users
   = subscribers; manager = support. Proves the contract against a different
   stack.

> Each host site is a **tenant**. The host already authenticates its users and
> signs the ultrahelpdesk identity token — we verify it, we never log anyone in.
> (Auth stacks to be confirmed per host at integration time.)
