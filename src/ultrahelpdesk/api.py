"""FastAPI surface (architecture §4): the host-token-gated ticket API.

Every endpoint is authenticated by a per-tenant HS256 host token (auth.py); the
`current_principal` dependency turns the bearer token into a verified Principal
and is the single seam where identity enters a request. `require_role` gates
manager-only endpoints, and tenancy is enforced by always scoping store calls to
`principal.tenant` — a manager can never read another tenant's rows.

The graph invoker is injected via `get_invoke` (overridable in tests through
FastAPI dependency_overrides) so the user-message path can drive the orchestrator
without ever touching a real LLM in tests. `decide`/`handle_user_message` live in
orchestrator.py; this module is just the HTTP shell + gates.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, cast

import jwt
from agentkit import get_logger
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.responses import Response

from . import composition
from .auth import AuthError, verify_host_token
from .config import AIMode, settings
from .events import (
    hub,
    message_event,
    staff_channel,
    status_event,
    ticket_channel,
    ticket_new_event,
)
from .graph import TicketState, build_graph, to_result
from .ingest import SignatureError, ingest_webhook, verify_signature
from .orchestrator import assert_transition
from .ratelimit import install_rate_limiting
from .schemas import (
    Message,
    Principal,
    Role,
    Ticket,
    TicketResult,
    TicketStatus,
    WebhookTicket,
)
from .store import InMemoryStore as InMemoryStore  # re-exported for tests (api.InMemoryStore)
from .store import PgStore, Store
from .widget import EMBED_JS, demo_page

# Built React/Vite/Tailwind SPA bundle (frontend/ -> here at build/deploy time).
# Two pages: static/widget/index.html (user) + static/staff/index.html (operator),
# plus shared static/assets/*. Absent in the test/dev tree, so every mount below
# is guarded on existence — the suite touches no dist and the vanilla widget at
# GET /widget/embed.js keeps working as the fallback.
_STATIC_DIR = Path(__file__).parent / "static"

# Module-level store so the TestClient + tests share one instance. In dev/tests
# the composition root returns a seeded InMemoryStore (zero infra); in prod the
# lifespan below REPLACES it with a PgStore over the async pool. `store` is read
# through `get_store()`, so a swap here propagates everywhere. The dev tenant +
# its hmac secret are seeded inside composition (from settings, never a committed
# literal, and never under Postgres) — SEC-04.
store: Store = composition.build_store()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prod-only store wiring (Plan 5 §1.3.1): swap InMemoryStore → PgStore.

    Guarded on `settings.use_pg_store` (APP_ENV=production) so the unit suite —
    which never sets APP_ENV and also overrides `get_store` — keeps the seeded
    in-memory store and touches no database. In prod we build a PgStore against
    `settings.database_url` (DB `helpdesk`), create the schema once, and rebind
    the module-level `store` that `get_store()` returns. Tenants are provisioned
    out-of-band via `ultrahelpdesk tenant add`, NOT seeded here.
    """
    global store
    # Bind the serving loop so write paths running in FastAPI's sync threadpool
    # can hop back onto it to publish SSE events (events.publish_threadsafe).
    hub.bind_loop(asyncio.get_running_loop())
    # Wire OpenTelemetry tracing once at startup. Self-disabling: a no-op unless
    # settings.otel_endpoint (OTEL_EXPORTER_OTLP_ENDPOINT) is set, so dev/tests
    # install no provider and emit no spans. Reached by both branches below.
    from . import observability

    observability.setup_tracing(app, settings)
    scheduler = None
    if settings.use_pg_store:
        # Prod: open the shared async Postgres pool (agentkit.db.pg_pool) for the
        # process lifetime, build the PgStore against it (creating the schema once),
        # and rebind the module-level `store`. The pool is exposed on app.state so
        # the live get_invoke can hand it to the tenant retriever.
        from agentkit.db import pg_pool

        async with pg_pool(settings) as pool:
            app.state.pool = pool
            store = await composition.build_pg_store(pool, PgStore)
            if settings.run_scheduler:
                from .scheduler import start_scheduler

                scheduler = start_scheduler(store, pool=pool)
            try:
                yield
            finally:
                if scheduler is not None:
                    scheduler.shutdown(wait=False)
        return
    # Dev/tests: in-memory store, no pool, no scheduler.
    app.state.pool = None
    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown(wait=False)


# In a prod-like env (use_pg_store) the interactive docs + raw OpenAPI schema are
# disabled — they leak the full route/schema surface to anonymous callers (F18).
_prod = settings.use_pg_store
app = FastAPI(
    title="ultrahelpdesk",
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None if _prod else "/docs",
    redoc_url=None if _prod else "/redoc",
    openapi_url=None if _prod else "/openapi.json",
)

# The widget embeds cross-origin, so CORS is an explicit host-origin allowlist
# (settings.cors_allow_origins) — NEVER "*" (F5). The dev default is an empty
# list = same-origin only; prod pins the host app's origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["authorization", "content-type"],
    allow_credentials=False,
)

# Rate limiting (SEC-05): wires the slowapi limiter + 429 handler + middleware.
# Inert outside prod (build_limiter(enabled=use_pg_store)) so the suite is never
# throttled and stays deterministic.
install_rate_limiting(app, settings)


@app.middleware("http")
async def _metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Record every served request into the in-process metrics counters.

    Feeds error_rate_5m / request volume for GET /metrics.json (the monitoring
    agent scrapes it). A failed handler still records a 500 so error spikes are
    visible. The /metrics.json scrape itself is recorded too — cheap and honest."""
    from . import metrics

    try:
        response = await call_next(request)
    except Exception:
        metrics.record_request(500)
        raise
    metrics.record_request(response.status_code)
    return response


class _StoreSecrets:
    """TenantSecrets adapter over a PRE-RESOLVED {tenant_id: hmac_secret} map.

    Auth must look up the verifying key by `iss` (= tenant id). The store's
    get_tenant is now async, but verify_host_token (auth.py) is a pure sync
    function — so the calling dependency awaits the tenant lookup up front and
    hands this sync adapter the already-fetched secret(s). Routing it through the
    same store keeps tenant registration in one place.
    """

    def __init__(self, secrets: dict[str, str | None]) -> None:
        self._secrets = secrets

    def secret_for(self, tenant_id: str) -> str | None:
        return self._secrets.get(tenant_id)


async def _store_secrets_for_token(s: Store, token: str) -> _StoreSecrets:
    """Resolve the verifying secret for a token's (unverified) `iss` from the store.

    We read the `iss` claim WITHOUT verifying (auth.py re-reads + verifies it), use
    it to await the tenant's hmac_secret, and wrap it in the sync _StoreSecrets
    adapter verify_host_token expects. An unknown/malformed token yields an empty
    map → verify_host_token raises 'unknown tenant', same as before."""
    try:
        iss = jwt.decode(token, options={"verify_signature": False}).get("iss")
    except jwt.InvalidTokenError:
        return _StoreSecrets({})
    if not iss or not isinstance(iss, str):
        return _StoreSecrets({})
    tenant = await s.get_tenant(iss)
    return _StoreSecrets({iss: tenant.hmac_secret if tenant else None})


# --- dependencies ---------------------------------------------------------


def get_store() -> Store:
    """The active Store. Overridable in tests, though tests usually reseed the
    module-level instance directly."""
    return store


async def current_principal(
    s: Store = Depends(get_store),
    authorization: str | None = Header(default=None),
) -> Principal:
    """Verify the bearer host token → Principal, else 401.

    Missing/malformed header and every AuthError (bad sig, expired, unknown
    tenant, bad role…) map to 401; we never leak which check failed beyond the
    message.
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization[len("bearer ") :].strip()
    try:
        return verify_host_token(token, await _store_secrets_for_token(s, token))
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


async def get_invoke(
    request: Request,
    s: Store = Depends(get_store),
    principal: Principal = Depends(current_principal),
) -> Callable[[str], Awaitable[TicketResult]]:
    """The graph invoker (text → TicketResult) injected into the orchestrator.

    Builds a TENANT-SCOPED graph so the live widget path grounds drafts in that
    tenant's KB — PgVectorRetriever in prod (settings.use_pgvector), in-memory in
    dev/tests. The shared async DB pool (app.state.pool) is threaded into the
    tenant retriever so its pgvector search runs against the process pool. Tests
    override this dependency wholesale via dependency_overrides, so the principal
    dependency added here is bypassed under TestClient.
    """
    from .rag.pg_retriever import tenant_retriever

    tenant = await s.get_tenant(principal.tenant)
    kb_ns = tenant.kb_namespace if tenant else principal.tenant
    pool = getattr(request.app.state, "pool", None)
    graph = build_graph(tenant_retriever(principal.tenant, kb_ns, pool=pool))

    async def _invoke(text: str) -> TicketResult:
        from .observability import run_config

        state: TicketState = {"ticket_id": "tkt_inline", "text": text}
        # ainvoke's default (v1) overload is typed dict[str, Any] | Any; the graph
        # actually returns the TicketState channel dict, so narrow for to_result.
        final = cast(
            "TicketState",
            await graph.ainvoke(
                state,
                config=run_config(
                    tenant=principal.tenant, ticket_id="tkt_inline", run_name="live-ticket"
                ),
            ),
        )
        return to_result(final)

    return _invoke


def require_role(role: Role) -> Callable[[Principal], Principal]:
    """Gate factory: 403 unless the verified principal holds `role`."""

    def _gate(principal: Principal = Depends(current_principal)) -> Principal:
        if principal.role is not role:
            raise HTTPException(status_code=403, detail="forbidden: wrong role")
        return principal

    return _gate


# --- realtime publish helpers --------------------------------------------


def _publish_message(tenant: str, ticket_id: str, msg: Message) -> None:
    """Push a new thread message to the ticket channel (user/staff watchers)."""
    hub.publish_threadsafe(
        ticket_channel(tenant, ticket_id),
        message_event(tenant, ticket_id, msg.model_dump(mode="json")),
    )


def _publish_status(tenant: str, ticket_id: str, status: TicketStatus) -> None:
    """Push a status change to the ticket channel."""
    hub.publish_threadsafe(
        ticket_channel(tenant, ticket_id), status_event(tenant, ticket_id, status.value)
    )


def _publish_new_messages_since(
    tenant: str, ticket_id: str, before: list[Message], after: list[Message]
) -> None:
    """Emit a message event for every message appended between two snapshots.

    The orchestrator (handle_user_message) appends messages internally; rather
    than thread the hub through it, the API boundary diffs the thread by id and
    publishes the tail it grew by. Order is preserved (the store keeps threads
    in created_at order).
    """
    seen = {m.id for m in before}
    for m in after:
        if m.id not in seen:
            _publish_message(tenant, ticket_id, m)


_log = get_logger("ultrahelpdesk.api")


def _spawn_bg(coro: Awaitable[None]) -> None:
    """Fire-and-forget a coroutine on the running loop so a user's POST returns
    instantly (the AI work runs out of band, streaming its result over SSE).
    Logs failures — an unawaited task would otherwise swallow exceptions."""
    task = asyncio.ensure_future(coro)

    def _done(t: "asyncio.Task[None]") -> None:
        exc = t.exception()
        if exc is not None:
            _log.error("ai_policy.bg_failed", error=str(exc), exc_info=exc)

    task.add_done_callback(_done)


async def _run_ai_policy(
    tenant: str,
    ticket_id: str,
    body: str,
    *,
    ai_mode: AIMode,
    invoke: Callable[[str], Awaitable[TicketResult]],
    store: Store,
) -> None:
    """Run the AI policy for one user message OUT OF BAND. ALWAYS persists triage +
    the draft for the operator; posts an AI reply to the USER only when decide()
    says so (confidence-gated). The reply (if any) reaches the widget over SSE, so
    the user's POST never blocks on the LLM round-trip."""
    from .events import draft_ready_event
    from .orchestrator import decide, triage_fields

    result = await invoke(body)
    decision = decide(ai_mode, result)
    ticket = await store.get_ticket(tenant, ticket_id)
    if ticket is None:
        return
    triage = triage_fields(result)
    if triage is not None:
        intent, urgency, category = triage
        updated = await store.set_intent_and_draft(
            tenant,
            ticket_id,
            intent=intent,
            urgency=urgency,
            category=category,
            draft=decision.ai_answer or "",
        )
        if updated is not None:
            ticket = updated
        hub.publish_threadsafe(
            staff_channel(tenant),
            draft_ready_event(
                tenant,
                ticket_id,
                draft=decision.ai_answer or "",
                intent=ticket.intent,
                urgency=ticket.urgency,
                category=ticket.external_category,
            ),
        )
    if decision.post_ai_message and decision.ai_answer is not None:
        ai_msg = await store.add_message(
            tenant,
            ticket_id,
            author_role=Role.manager,
            author_sub="ai",
            body=decision.ai_answer,
            is_ai=True,
        )
        if ai_msg is not None:
            _publish_message(tenant, ticket_id, ai_msg)
    if decision.new_status != ticket.status:
        try:
            assert_transition(ticket.status, decision.new_status)
        except ValueError:
            return  # status moved under us between fetch and apply; skip
        updated = await store.set_status(tenant, ticket_id, decision.new_status)
        if updated is not None:
            _publish_status(tenant, ticket_id, updated.status)


# --- request/response bodies ---------------------------------------------


class OpenTicketRequest(BaseModel):
    subject: str
    body: str


class MessageRequest(BaseModel):
    body: str


class ReplyRequest(BaseModel):
    body: str


class TicketView(BaseModel):
    """A ticket plus its thread — the read shape for ticket endpoints."""

    ticket: Ticket
    messages: list[Message]


class StaffTicketView(BaseModel):
    """The full thread a staff console needs to review one ticket.

    `ticket` already carries the current AI `draft` + `intent`/`urgency`/
    `external_category` (the triage), so the console renders the draft inline for
    the operator to edit/send. `draft` is surfaced as a top-level field too for
    convenience. draft_only — the operator sends; the helpdesk never does."""

    ticket: Ticket
    messages: list[Message]
    draft: str | None = None
    intent: str | None = None
    urgency: str | None = None
    category: str | None = None


# --- user endpoints -------------------------------------------------------


@app.post("/tickets", response_model=TicketView, status_code=201)
async def open_ticket(
    req: OpenTicketRequest,
    principal: Principal = Depends(require_role(Role.user)),
    s: Store = Depends(get_store),
    invoke: Callable[[str], Awaitable[TicketResult]] = Depends(get_invoke),
) -> TicketView:
    """Open a ticket (first message) and run the AI policy on that first message.

    create_ticket already persists the opening user Message, so we do NOT call
    handle_user_message here (it would double-post the user turn). Instead we run
    decide() manually on the created ticket and post any AI draft + transition.
    """
    tenant = await s.get_tenant(principal.tenant)
    assert tenant is not None  # token verified against this tenant's secret
    ticket, opening_msg = await s.create_ticket(
        principal.tenant,
        subject=req.subject,
        opened_by=principal.sub,
        body=req.body,
    )
    # Realtime: announce the new ticket on the operator feed and the opening
    # message on the ticket channel (an operator may already be watching).
    hub.publish_threadsafe(
        staff_channel(principal.tenant),
        ticket_new_event(principal.tenant, ticket.model_dump(mode="json")),
    )
    _publish_message(principal.tenant, ticket.id, opening_msg)
    # Run the AI policy OUT OF BAND so this POST returns immediately — the user's
    # widget shows their message at once, and any AI reply (only when confident,
    # per decide()) streams in over SSE a moment later. The draft + triage for the
    # operator are persisted by the background task too.
    if tenant.ai_mode is not AIMode.off:
        _spawn_bg(
            _run_ai_policy(
                principal.tenant,
                ticket.id,
                req.body,
                ai_mode=tenant.ai_mode,
                invoke=invoke,
                store=s,
            )
        )
    return TicketView(ticket=ticket, messages=[opening_msg])


@app.get("/tickets/mine", response_model=list[Ticket])
async def my_tickets(
    principal: Principal = Depends(require_role(Role.user)),
    s: Store = Depends(get_store),
) -> list[Ticket]:
    """List only the caller's own tickets within their tenant."""
    return await s.list_user_tickets(principal.tenant, principal.sub)


@app.post("/tickets/{ticket_id}/messages", response_model=TicketView)
async def post_message(
    ticket_id: str,
    req: MessageRequest,
    principal: Principal = Depends(require_role(Role.user)),
    s: Store = Depends(get_store),
    invoke: Callable[[str], Awaitable[TicketResult]] = Depends(get_invoke),
) -> TicketView:
    """Send a message in the caller's OWN ticket; drives the AI policy.

    404 (not 403) if the ticket is missing, belongs to another tenant, or was
    opened by a different user — we never confirm a foreign ticket's existence.
    """
    ticket = await s.get_ticket(principal.tenant, ticket_id)
    if ticket is None or ticket.opened_by != principal.sub:
        raise HTTPException(status_code=404, detail="ticket not found")
    if ticket.status is TicketStatus.closed:
        # `closed` is terminal (§2): a user reopens by opening a new ticket.
        raise HTTPException(status_code=409, detail="ticket is closed")
    tenant = await s.get_tenant(principal.tenant)
    assert tenant is not None
    # Persist + publish the user's message synchronously so the POST returns at
    # once; the AI policy runs OUT OF BAND (reply, if confident, streams over SSE).
    user_msg = await s.add_message(
        principal.tenant,
        ticket_id,
        author_role=Role.user,
        author_sub=ticket.opened_by,
        body=req.body,
        is_ai=False,
    )
    if user_msg is not None:
        _publish_message(principal.tenant, ticket_id, user_msg)
    # A reply to a `resolved` ticket reopens it first, so the background policy's
    # absolute status target stays a legal transition from `open`.
    if ticket.status is TicketStatus.resolved:
        reopened = await s.set_status(principal.tenant, ticket_id, TicketStatus.open)
        if reopened is not None:
            ticket = reopened
            _publish_status(principal.tenant, ticket_id, ticket.status)
    if tenant.ai_mode is not AIMode.off:
        _spawn_bg(
            _run_ai_policy(
                principal.tenant,
                ticket_id,
                req.body,
                ai_mode=tenant.ai_mode,
                invoke=invoke,
                store=s,
            )
        )
    return TicketView(ticket=ticket, messages=await s.list_messages(principal.tenant, ticket_id))


# --- realtime SSE streams -------------------------------------------------


async def _sse_token_principal(s: Store, token: str | None) -> Principal:
    """Verify a host token passed to an SSE endpoint → Principal, else 401.

    EventSource (the browser SSE client) cannot set an Authorization header, so
    the widget/console pass the host token as the `access_token` query param.
    We still verify it exactly like the header path (same auth.py seam)."""
    if not token:
        raise HTTPException(status_code=401, detail="missing token")
    try:
        return verify_host_token(token, await _store_secrets_for_token(s, token))
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/tickets/{ticket_id}/stream")
async def stream_ticket(
    ticket_id: str,
    request: Request,
    s: Store = Depends(get_store),
    access_token: str | None = Query(default=None),
) -> EventSourceResponse:
    """SSE: live thread for ONE ticket — new messages + status changes.

    User-role, tenant-scoped, owner-scoped: 404 if the ticket is missing, on
    another tenant, or opened by a different user (never leak existence). The
    stream first replays the current thread as `message` events (so a fresh
    EventSource is consistent), then tails the ticket channel until the client
    disconnects. A periodic comment keepalive prevents idle-proxy timeouts."""
    principal = await _sse_token_principal(s, access_token)
    if principal.role is not Role.user:
        raise HTTPException(status_code=403, detail="forbidden: wrong role")
    ticket = await s.get_ticket(principal.tenant, ticket_id)
    if ticket is None or ticket.opened_by != principal.sub:
        raise HTTPException(status_code=404, detail="ticket not found")

    channel = ticket_channel(principal.tenant, ticket_id)
    snapshot = await s.list_messages(principal.tenant, ticket_id)

    async def gen() -> AsyncIterator[dict[str, Any]]:
        # Initial snapshot so a (re)connecting client never misses prior turns.
        for m in snapshot:
            ev = message_event(principal.tenant, ticket_id, m.model_dump(mode="json"))
            yield {"event": "message", "data": json.dumps(ev)}
        async for event in hub.subscribe(channel):
            if await request.is_disconnected():
                break
            yield {"event": event["type"], "data": json.dumps(event)}

    return EventSourceResponse(gen())


@app.get("/staff/stream")
async def stream_staff(
    request: Request,
    s: Store = Depends(get_store),
    access_token: str | None = Query(default=None),
) -> EventSourceResponse:
    """SSE: operator feed for the tenant — new tickets + draft-ready events.

    Manager-role, tenant-scoped. This is the realtime DRAFT push-back: when the
    analysis path attaches an AI draft, a `draft_ready` event lands here so the
    operator can review/send it. No snapshot replay — the console fetches the
    open-ticket list via GET /tickets on mount; the stream carries deltas."""
    principal = await _sse_token_principal(s, access_token)
    if principal.role is not Role.manager:
        raise HTTPException(status_code=403, detail="forbidden: wrong role")

    channel = staff_channel(principal.tenant)

    async def gen() -> AsyncIterator[dict[str, Any]]:
        async for event in hub.subscribe(channel):
            if await request.is_disconnected():
                break
            yield {"event": event["type"], "data": json.dumps(event)}

    return EventSourceResponse(gen())


# --- fleet ops (cross-tenant, read-only) ----------------------------------


def ops_guard(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Authorize a fleet-ops caller (the dashboard): a token signed with the
    shared fleet secret (settings.ops_jwt_secret), role admin/manager. Distinct
    from the per-tenant HMAC path — this is cross-tenant and read-only."""
    if not settings.ops_jwt_secret:
        raise HTTPException(status_code=503, detail="ops not configured")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization[len("bearer ") :].strip()
    try:
        claims = jwt.decode(
            token, settings.ops_jwt_secret, algorithms=["HS256"], options={"require": ["exp"]}
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="invalid ops token") from exc
    if claims.get("role") not in ("admin", "manager"):
        raise HTTPException(status_code=403, detail="ops admin required")
    return claims


@app.get("/admin/overview")
async def admin_overview(
    _: dict[str, Any] = Depends(ops_guard), s: Store = Depends(get_store)
) -> dict[str, Any]:
    """Read-only cross-tenant ticket overview for the fleet dashboard."""
    return await s.ticket_overview()


# --- fleet ops (cross-tenant, ticket operate) -----------------------------
# These are PARALLEL to the per-tenant manager endpoints (GET /tickets,
# GET/POST /tickets/{id}/reply|close): same store + assert_transition logic, but
# gated by the shared-fleet ops token (ops_guard) instead of a per-tenant HMAC
# host token, and the {tenant} comes from the path so an ops caller can read +
# operate ANY tenant WITHOUT that tenant's HMAC secret. The dashboard's
# llm-gateway-reply UI (example.com) consumes these. The per-tenant manager
# endpoints below are untouched — both surfaces coexist.
#
# draft_only invariant: a reply here is a HUMAN send (is_ai=false) that resolves;
# the AI never auto-sends from this path (no decide()/invoke wiring at all).


@app.get("/admin/tickets", response_model=list[Ticket])
async def admin_list_tickets(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str = Query(...),
    status: TicketStatus | None = Query(default=None),
) -> list[Ticket]:
    """Cross-tenant: list ONE tenant's tickets (ops-auth), optionally by status.

    Each Ticket row already carries intent/urgency/external_category/draft/
    classified (support-intel triage), so the dashboard renders badges + a
    'draft ready' marker without a second fetch. `tenant` is required and scopes
    every store call — an ops call never mixes tenants."""
    return await s.list_tickets(tenant, status=status)


@app.get("/admin/tickets/{tenant}/{ticket_id}", response_model=StaffTicketView)
async def admin_get_ticket_thread(
    tenant: str,
    ticket_id: str,
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
) -> StaffTicketView:
    """Cross-tenant: the full thread for one ticket (ops-auth) — ticket +
    messages + current AI draft + intent/urgency/category triage. 404 when the
    ticket is missing or not in `{tenant}` (the path tenant scopes the lookup, so
    a wrong-tenant id reads as not-found — existence never leaks across tenants)."""
    ticket = await s.get_ticket(tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return StaffTicketView(
        ticket=ticket,
        messages=await s.list_messages(tenant, ticket_id),
        draft=ticket.draft,
        intent=ticket.intent,
        urgency=ticket.urgency,
        category=ticket.external_category,
    )


@app.post("/admin/tickets/{tenant}/{ticket_id}/reply", response_model=TicketView)
async def admin_reply(
    tenant: str,
    ticket_id: str,
    req: ReplyRequest,
    claims: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
) -> TicketView:
    """Cross-tenant ops HUMAN reply (the dashboard operator's send).

    Mirrors the per-tenant `manager_reply` exactly: a real human (is_ai=false,
    author_role=manager, author_sub = the ops token `sub`) message, and sending
    an answer resolves a ticket that is open or pending_human via the same
    assert_transition state machine. Publishes the SSE message + status events on
    the ticket channel so any watcher (user widget / staff console) updates live.
    404 for a missing / wrong-tenant ticket. draft_only — this is a human send;
    no AI is invoked and nothing is auto-sent."""
    ticket = await s.get_ticket(tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    author_sub = str(claims.get("sub") or "ops")
    reply_msg = await s.add_message(
        tenant,
        ticket_id,
        author_role=Role.manager,
        author_sub=author_sub,
        body=req.body,
        is_ai=False,
    )
    if reply_msg is not None:
        _publish_message(tenant, ticket_id, reply_msg)
    if ticket.status in (TicketStatus.open, TicketStatus.pending_human):
        assert_transition(ticket.status, TicketStatus.resolved)
        updated = await s.set_status(tenant, ticket_id, TicketStatus.resolved)
        if updated is not None:
            ticket = updated
            _publish_status(tenant, ticket_id, ticket.status)
    else:
        ticket = await s.get_ticket(tenant, ticket_id) or ticket
    return TicketView(ticket=ticket, messages=await s.list_messages(tenant, ticket_id))


@app.post("/admin/tickets/{tenant}/{ticket_id}/close", response_model=Ticket)
async def admin_close(
    tenant: str,
    ticket_id: str,
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
) -> Ticket:
    """Cross-tenant ops close (ops-auth). An OPERATOR force-close: closes from ANY
    non-closed state by walking the legal §2 path (open/pending_human → resolved →
    closed) so the dashboard's "Close ticket" always works without a prior reply.
    Idempotent on an already-closed ticket. 404 for a missing / wrong-tenant
    ticket. SSE status published for each transition.

    NOTE: this is intentionally more permissive than the strict per-tenant
    `manager_close` (which still requires resolved → closed); the ops surface is
    the operator console, where closing a backlog ticket directly is expected."""
    ticket = await s.get_ticket(tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    if ticket.status is TicketStatus.closed:
        return ticket  # idempotent
    # Walk to resolved first when needed (open/pending_human → resolved is legal),
    # then resolved → closed — each a legal transition in the §2 state machine.
    if ticket.status in (TicketStatus.open, TicketStatus.pending_human):
        resolved = await s.set_status(tenant, ticket_id, TicketStatus.resolved)
        if resolved is not None:
            ticket = resolved
            _publish_status(tenant, ticket_id, ticket.status)
    updated = await s.set_status(tenant, ticket_id, TicketStatus.closed)
    if updated is not None:
        _publish_status(tenant, ticket_id, updated.status)
    return updated or ticket


# --- support-intelligence: webhook ingest (HMAC-gated, NOT ops-gated) ------


@app.post("/webhook/tickets/{tenant}")
async def webhook_tickets(
    tenant: str,
    request: Request,
    s: Store = Depends(get_store),
    x_signature: str | None = Header(default=None),
) -> JSONResponse:
    """Receive a ticket event PUSHED by a product. The integration model: the
    product computes hex HMAC-SHA256 of the raw body with its tenant secret and
    sends it as X-Signature. We verify against the tenant's stored hmac_secret,
    normalise, and idempotently upsert. We NEVER answer the user from here.

    401 unknown tenant / bad signature; 422 unparseable body; 200 {ingested, ticket_id}.
    """
    raw = await request.body()
    t = await s.get_tenant(tenant)
    if t is None:
        # Don't leak which tenants exist; same 401 shape as a bad signature.
        raise HTTPException(status_code=401, detail="unknown tenant or bad signature")
    try:
        verify_signature(t.hmac_secret, raw, x_signature)
    except SignatureError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    try:
        payload = WebhookTicket.model_validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    ticket_id = await ingest_webhook(s, tenant, payload)
    return JSONResponse({"ingested": True, "ticket_id": ticket_id})


# --- support-intelligence: ops-authenticated admin surface -----------------


@app.get("/admin/stats")
async def admin_stats(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str | None = Query(default=None),
) -> dict[str, Any]:
    """ok/not-ok + breakdowns. ?tenant=<t> for one tenant, omit for the fleet."""
    from .stats import fleet_stats, tenant_stats

    stats = await tenant_stats(s, tenant) if tenant else await fleet_stats(s)
    return stats.model_dump()


@app.get("/admin/insights")
async def admin_insights(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str = Query(...),
) -> dict[str, Any]:
    """Latest persisted insights report for a tenant: {markdown, stats, created_at}."""
    report = await s.get_latest_report(tenant)
    if report is None:
        raise HTTPException(status_code=404, detail="no report yet; POST /admin/insights/generate")
    return {
        "markdown": report.markdown,
        "stats": report.stats,
        "created_at": report.created_at.isoformat(),
    }


@app.get("/admin/issues")
async def admin_issues(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str = Query(...),
) -> dict[str, Any]:
    """Structured dev-tasks/issues from the latest insights report (decision 3).

    Returns the `issues` array persisted in the report's stats — the migrated
    `support_dev_tasks` backlog the team acts on. 404 if no report exists yet."""
    report = await s.get_latest_report(tenant)
    if report is None:
        raise HTTPException(status_code=404, detail="no report yet; POST /admin/insights/generate")
    return {
        "tenant": tenant,
        "created_at": report.created_at.isoformat(),
        "issues": report.stats.get("issues", []),
    }


@app.post("/admin/analyze")
async def admin_analyze(
    request: Request,
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str = Query(...),
) -> dict[str, Any]:
    """Run the draft+intent batch over a tenant's unclassified ingested tickets."""
    from .analysis import analyze_tenant

    pool = getattr(request.app.state, "pool", None)
    classified = await analyze_tenant(s, tenant, pool=pool)
    return {"tenant": tenant, "classified": classified}


@app.post("/admin/insights/generate")
async def admin_generate_insights(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str = Query(...),
    period: str = Query(default="30d"),
) -> dict[str, Any]:
    """Generate + persist a fresh insights report. `period` like '30d' / '7d'."""
    from .insights import generate_insights

    days = _parse_period_days(period)
    report = await generate_insights(s, tenant, period_days=days)
    return {
        "tenant": tenant,
        "report_id": report.id,
        "markdown": report.markdown,
        "stats": report.stats,
    }


def _parse_period_days(period: str) -> int:
    """Parse '30d' / '12h' / '4w' → days (rounded up, min 1). Defaults to 30."""
    p = (period or "30d").strip().lower()
    try:
        if p.endswith("d"):
            return max(int(p[:-1]), 1)
        if p.endswith("w"):
            return max(int(p[:-1]) * 7, 1)
        if p.endswith("h"):
            return max((int(p[:-1]) + 23) // 24, 1)
        return max(int(p), 1)
    except ValueError:
        return 30


# --- RAG knowledge base: ops-authenticated ingest + stats ------------------


class KbEntry(BaseModel):
    """One KB entry to ingest. Either a FAQ pair (question/answer) or a doc
    (text); `doc_id` keeps re-ingest idempotent; `tags` are stored verbatim."""

    doc_id: str | None = None
    question: str | None = None
    answer: str | None = None
    text: str | None = None
    tags: list[str] = []


class KbIngestRequest(BaseModel):
    kb_namespace: str
    tenant: str | None = None  # defaults to kb_namespace when omitted
    entries: list[KbEntry]


@app.post("/admin/kb/ingest")
async def admin_kb_ingest(
    req: KbIngestRequest,
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
) -> dict[str, Any]:
    """Chunk + embed + upsert KB entries for a tenant namespace (idempotent).

    ops-gated (cross-tenant fleet op). The embedder is the real Ollama embedder;
    the upsert is keyed by (tenant, kb_namespace, doc_id, chunk_id) so re-ingest
    overwrites. NEVER posts anything to a user — this only fills the RAG corpus."""
    from .kb_ingest import ingest_entries

    tenant = req.tenant or req.kb_namespace
    entries = [e.model_dump() for e in req.entries]
    try:
        result = await ingest_entries(s, tenant, req.kb_namespace, entries)
    except Exception as exc:  # noqa: BLE001 - surface embed/DB failures as 502
        raise HTTPException(status_code=502, detail=f"kb ingest failed: {exc}") from exc
    return {"tenant": tenant, "kb_namespace": req.kb_namespace, **result}


@app.get("/admin/kb/stats")
async def admin_kb_stats(
    _: dict[str, Any] = Depends(ops_guard),
    s: Store = Depends(get_store),
    tenant: str | None = Query(default=None),
) -> dict[str, Any]:
    """Chunk count per kb_namespace. ?tenant=<t> to scope to one tenant."""
    return {"namespaces": await s.kb_stats(tenant)}


# --- support-intelligence: embeddable widget (frontend half) ---------------


@app.get("/widget/embed.js")
def widget_embed_js() -> PlainTextResponse:
    """Embed loader. A product sets window.ULTRAHELPDESK_BASEURL + _TOKEN, then
    includes this script; it injects the built React widget (an iframe to
    GET /widget/ carrying the host-minted user token) when the bundle is present,
    else falls back to the dependency-free vanilla panel (EMBED_JS). Either way a
    product only needs the two globals + this one <script> tag."""
    return PlainTextResponse(EMBED_JS, media_type="application/javascript")


def _spa_index(page: str) -> Path | None:
    """Path to a built SPA page (widget|staff) index.html, if the bundle exists."""
    candidate = _STATIC_DIR / page / "index.html"
    return candidate if candidate.is_file() else None


@app.get("/widget/", response_class=HTMLResponse)
def widget_index() -> HTMLResponse:
    """Serve the built React user widget if present; else the vanilla demo page.

    The host injects ULTRAHELPDESK_TOKEN (and BASEURL) before the bundle runs —
    via the embed.js iframe URL globals or a server-side template — so this static
    file needs no per-user rendering."""
    index = _spa_index("widget")
    if index is not None:
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return HTMLResponse(demo_page())


@app.get("/staff/", response_class=HTMLResponse)
def staff_index() -> HTMLResponse:
    """Serve the built React staff console (operator UI). 404 until the frontend
    bundle is built (frontend/ -> static/) — it has no vanilla fallback."""
    index = _spa_index("staff")
    if index is None:
        raise HTTPException(status_code=404, detail="staff console bundle not built")
    return HTMLResponse(index.read_text(encoding="utf-8"))


# --- manager endpoints ----------------------------------------------------


@app.get("/tickets", response_model=list[Ticket])
async def list_all_tickets(
    principal: Principal = Depends(require_role(Role.manager)),
    s: Store = Depends(get_store),
    status: TicketStatus | None = Query(default=None),
) -> list[Ticket]:
    """List ALL of the tenant's tickets (manager view), optionally by status."""
    return await s.list_tickets(principal.tenant, status=status)


@app.get("/tickets/{ticket_id}", response_model=StaffTicketView)
async def get_ticket_thread(
    ticket_id: str,
    principal: Principal = Depends(require_role(Role.manager)),
    s: Store = Depends(get_store),
) -> StaffTicketView:
    """Full thread for the staff console: ticket + messages + current AI draft +
    intent/urgency/category. 404 for a missing / foreign-tenant ticket so
    existence never leaks across tenants."""
    ticket = await s.get_ticket(principal.tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return StaffTicketView(
        ticket=ticket,
        messages=await s.list_messages(principal.tenant, ticket_id),
        draft=ticket.draft,
        intent=ticket.intent,
        urgency=ticket.urgency,
        category=ticket.external_category,
    )


@app.post("/tickets/{ticket_id}/reply", response_model=TicketView)
async def manager_reply(
    ticket_id: str,
    req: ReplyRequest,
    principal: Principal = Depends(require_role(Role.manager)),
    s: Store = Depends(get_store),
) -> TicketView:
    """Manager replies (sends/edits an AI draft as a real human reply).

    A plain manager-authored message; sending an answer resolves a ticket that is
    open or awaiting a human. 404 for a foreign-tenant ticket.
    """
    ticket = await s.get_ticket(principal.tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    reply_msg = await s.add_message(
        principal.tenant,
        ticket_id,
        author_role=Role.manager,
        author_sub=principal.sub,
        body=req.body,
        is_ai=False,
    )
    if reply_msg is not None:
        # Realtime: the human reply lands on the user's live thread immediately.
        _publish_message(principal.tenant, ticket_id, reply_msg)
    # A human reply marks the ticket resolved when it was open/pending_human.
    if ticket.status in (TicketStatus.open, TicketStatus.pending_human):
        assert_transition(ticket.status, TicketStatus.resolved)
        updated = await s.set_status(principal.tenant, ticket_id, TicketStatus.resolved)
        if updated is not None:
            ticket = updated
            _publish_status(principal.tenant, ticket_id, ticket.status)
    else:
        ticket = await s.get_ticket(principal.tenant, ticket_id) or ticket
    return TicketView(ticket=ticket, messages=await s.list_messages(principal.tenant, ticket_id))


@app.post("/tickets/{ticket_id}/close", response_model=Ticket)
async def manager_close(
    ticket_id: str,
    principal: Principal = Depends(require_role(Role.manager)),
    s: Store = Depends(get_store),
) -> Ticket:
    """Close a ticket. Only `resolved → closed` is legal (§2); 409 otherwise.

    404 for a foreign-tenant ticket so existence never leaks across tenants.
    """
    ticket = await s.get_ticket(principal.tenant, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    try:
        assert_transition(ticket.status, TicketStatus.closed)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    updated = await s.set_status(principal.tenant, ticket_id, TicketStatus.closed)
    if updated is not None:
        _publish_status(principal.tenant, ticket_id, updated.status)
    return updated or ticket


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> JSONResponse:
    """Readiness: in prod, the async Postgres pool answers a trivial query; in
    dev/in-memory there is no pool so the store is always ready. Shape mirrors
    agentkit's readyz ({ready, checks}) so the dashboard + any proxy can use it.
    503 when a dependency is down so it isn't routed to prematurely."""
    checks: dict[str, bool] = {}
    pool = getattr(app.state, "pool", None)
    if pool is not None:
        try:
            async with pool.connection() as conn:
                await conn.execute("SELECT 1")
            checks["postgres"] = True
        except Exception:  # noqa: BLE001 - readiness probe must not raise
            checks["postgres"] = False
    ready = all(checks.values())  # no checks (dev) -> ready
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"ready": ready, "checks": checks},
    )


@app.get("/metrics.json")
async def metrics_json(s: Store = Depends(get_store)) -> dict[str, Any]:
    """Lightweight scrape surface for the fleet monitor (PUBLIC, cheap).

    Mirrors the agentkit metrics idea but self-contained: in-process counters
    (uptime, rolling 5m error rate, last analyze/insights timestamps) plus live
    ticket counts + KB chunk count read straight from the Store. The monitoring
    agent polls this to bring the helpdesk under fleet monitoring. No secrets, no
    per-ticket data — safe to expose unauthenticated alongside /healthz."""
    from . import metrics

    snap = metrics.snapshot()
    try:
        overview = await s.ticket_overview()
        counts = overview.get("counts", {})
    except Exception:  # noqa: BLE001 - metrics must never 500 the scrape
        counts = {}
    try:
        kb_chunks = await s.kb_chunk_count()
    except Exception:  # noqa: BLE001
        kb_chunks = 0
    tickets = {
        "total": sum(int(v) for v in counts.values()),
        "open": int(counts.get("open", 0)),
        "pending_human": int(counts.get("pending_human", 0)),
        "resolved": int(counts.get("resolved", 0)),
        "closed": int(counts.get("closed", 0)),
    }
    return {
        "agent": "ultrahelpdesk",
        "uptime_s": snap["uptime_s"],
        "tickets": tickets,
        "error_rate_5m": snap["error_rate_5m"],
        "last_analyze_at": snap["last_analyze_at"],
        "last_insights_at": snap["last_insights_at"],
        "kb_chunks": kb_chunks,
    }


# --- built SPA assets -----------------------------------------------------
# Vite (base:'./') emits hashed JS/CSS into static/assets/; both SPA pages
# (served from /widget/ and /staff/) reference them as ../assets/<hash>, which
# resolves to /assets/<hash>. Mount last so it never shadows an API route, and
# only when the bundle is present (test/dev tree has no static/, so no mount).
_ASSETS_DIR = _STATIC_DIR / "assets"
if _ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")


# A favicon many bundlers reference; served from the build root if present.
@app.get("/favicon.ico")
def favicon() -> FileResponse:
    ico = _STATIC_DIR / "favicon.ico"
    if not ico.is_file():
        raise HTTPException(status_code=404, detail="no favicon")
    return FileResponse(str(ico))
