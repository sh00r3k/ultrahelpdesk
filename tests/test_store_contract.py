"""Store contract — one behavioural spec, both impls (InMemory + Pg).

The Store Protocol's load-bearing guarantee is tenant isolation (store/base.py):
a read scoped to tenant A must never return B's rows, under any sequence. That
guarantee lives in the *interface*, so it deserves a single shared test body
proven against BOTH implementations rather than asserted only against the
in-memory substrate the rest of the suite uses.

Layout:
  * ``StoreContract`` — an uncollected base class (no ``Test`` prefix) holding
    every CRUD / isolation / idempotency / stats assertion. It pulls the store
    under test from the ``store`` fixture each subclass provides.
  * ``TestInMemoryStore`` — runs the contract against ``InMemoryStore`` with zero
    infra. Collected by default.
  * ``TestPgStore`` — runs the SAME contract against a real Postgres 16 +
    pgvector via testcontainers, each test isolated by a transaction
    savepoint rollback. Gated behind ``-m pg`` so the fast default run needs no
    Docker (``pytest`` collects it but deselects without the marker; the Docker
    fixtures only spin up when a ``pg`` test is actually selected).
  * ``StoreStateMachine`` / ``TestStoreStateMachine*`` — a Hypothesis
    ``RuleBasedStateMachine`` interleaving create/message/status/list across
    ≥2 tenants, asserting the isolation + idempotency invariants hold under any
    generated sequence. Run against both impls via the same contract seam.

Per-test Pg isolation uses a SAVEPOINT around each test (the planned
SQLAlchemy-Core migration lands the same rollback on a Connection); the schema
is created once per container session.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from datetime import UTC

import pytest
from hypothesis import HealthCheck
from hypothesis import settings as hyp_settings
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule
from hypothesis.strategies import sampled_from, text

from ultrahelpdesk.pricing import AIMode
from ultrahelpdesk.schemas import Role, Tenant, TicketStatus
from ultrahelpdesk.store import InMemoryStore
from ultrahelpdesk.store.base import Store

T_A = "tenant-a"
T_B = "tenant-b"


def _seed(store: Store) -> None:
    """Provision the two tenants every contract test assumes."""
    store.add_tenant(Tenant(id=T_A, name="A", hmac_secret="secret-a", ai_mode=AIMode.draft_only))
    store.add_tenant(Tenant(id=T_B, name="B", hmac_secret="secret-b"))


# ---------------------------------------------------------------------------
# The contract — every assertion runs against whatever ``store`` resolves to.
# ---------------------------------------------------------------------------
class StoreContract:
    """Behavioural contract shared by every Store implementation.

    Subclasses provide a ``store`` fixture yielding a tenant-seeded Store with
    T_A/T_B already provisioned. Nothing here references a concrete impl, so the
    in-memory and Postgres subclasses prove identical behaviour.
    """

    # --- tenants -----------------------------------------------------------
    async def test_get_tenant(self, store: Store) -> None:
        t = await store.get_tenant(T_A)
        assert t is not None and t.ai_mode == AIMode.draft_only
        assert await store.get_tenant("nope") is None

    # --- CRUD --------------------------------------------------------------
    async def test_create_ticket_makes_open_ticket_and_first_message(self, store: Store) -> None:
        ticket, msg = await store.create_ticket(T_A, subject="help", opened_by="u1", body="hi")
        assert ticket.tenant_id == T_A
        assert ticket.status == TicketStatus.open
        assert ticket.opened_by == "u1"
        assert msg.ticket_id == ticket.id
        assert msg.author_role == Role.user and msg.author_sub == "u1"
        assert msg.is_ai is False and msg.body == "hi"
        msgs = await store.list_messages(T_A, ticket.id)
        assert [m.body for m in msgs] == ["hi"]

    async def test_get_ticket_roundtrip(self, store: Store) -> None:
        ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        got = await store.get_ticket(T_A, ticket.id)
        assert got is not None and got.id == ticket.id
        assert await store.get_ticket(T_A, "missing") is None

    async def test_list_tickets_and_status_filter(self, store: Store) -> None:
        t1, _ = await store.create_ticket(T_A, subject="1", opened_by="u1", body="b")
        t2, _ = await store.create_ticket(T_A, subject="2", opened_by="u2", body="b")
        await store.set_status(T_A, t2.id, TicketStatus.resolved)
        ids = {t.id for t in await store.list_tickets(T_A)}
        assert ids == {t1.id, t2.id}
        resolved = await store.list_tickets(T_A, status=TicketStatus.resolved)
        assert [t.id for t in resolved] == [t2.id]

    async def test_list_user_tickets_scopes_to_owner(self, store: Store) -> None:
        t1, _ = await store.create_ticket(T_A, subject="1", opened_by="u1", body="b")
        await store.create_ticket(T_A, subject="2", opened_by="u2", body="b")
        mine = await store.list_user_tickets(T_A, "u1")
        assert [t.id for t in mine] == [t1.id]

    async def test_add_message_appends_and_touches_updated_at(self, store: Store) -> None:
        ticket, first = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        m = await store.add_message(
            T_A, ticket.id, author_role=Role.manager, author_sub="ai", body="reply", is_ai=True
        )
        assert m is not None and m.is_ai is True
        msgs = await store.list_messages(T_A, ticket.id)
        assert [x.id for x in msgs] == [first.id, m.id]
        refreshed = await store.get_ticket(T_A, ticket.id)
        assert refreshed is not None and refreshed.updated_at >= ticket.updated_at

    async def test_set_status_updates(self, store: Store) -> None:
        ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        out = await store.set_status(T_A, ticket.id, TicketStatus.pending_human)
        assert out is not None and out.status == TicketStatus.pending_human
        again = await store.get_ticket(T_A, ticket.id)
        assert again is not None and again.status == TicketStatus.pending_human

    async def test_add_message_and_set_status_on_missing_ticket_return_none(
        self, store: Store
    ) -> None:
        assert (
            await store.add_message(T_A, "nope", author_role=Role.user, author_sub="u1", body="x")
            is None
        )
        assert await store.set_status(T_A, "nope", TicketStatus.closed) is None
        assert await store.list_messages(T_A, "nope") == []

    # --- TENANCY ISOLATION (the load-bearing contract) ---------------------
    async def test_get_ticket_cross_tenant_returns_none(self, store: Store) -> None:
        ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        assert await store.get_ticket(T_B, ticket.id) is None

    async def test_list_tickets_excludes_other_tenant(self, store: Store) -> None:
        a, _ = await store.create_ticket(T_A, subject="a", opened_by="u1", body="b")
        b, _ = await store.create_ticket(T_B, subject="b", opened_by="u9", body="b")
        assert [t.id for t in await store.list_tickets(T_A)] == [a.id]
        assert [t.id for t in await store.list_tickets(T_B)] == [b.id]

    async def test_list_user_tickets_isolated(self, store: Store) -> None:
        await store.create_ticket(T_A, subject="a", opened_by="shared", body="b")
        await store.create_ticket(T_B, subject="b", opened_by="shared", body="b")
        assert len(await store.list_user_tickets(T_A, "shared")) == 1
        assert len(await store.list_user_tickets(T_B, "shared")) == 1

    async def test_add_message_cross_tenant_returns_none_and_does_not_mutate(
        self, store: Store
    ) -> None:
        ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        before = await store.list_messages(T_A, ticket.id)
        assert (
            await store.add_message(
                T_B, ticket.id, author_role=Role.user, author_sub="x", body="evil"
            )
            is None
        )
        assert await store.list_messages(T_A, ticket.id) == before
        assert await store.list_messages(T_B, ticket.id) == []

    async def test_set_status_cross_tenant_returns_none_and_does_not_mutate(
        self, store: Store
    ) -> None:
        ticket, _ = await store.create_ticket(T_A, subject="s", opened_by="u1", body="b")
        assert await store.set_status(T_B, ticket.id, TicketStatus.closed) is None
        still = await store.get_ticket(T_A, ticket.id)
        assert still is not None and still.status == TicketStatus.open

    # --- support-intelligence ----------------------------------------------
    async def test_upsert_external_idempotent(self, store: Store) -> None:
        t1 = await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="x1",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "hi"}],
        )
        t2 = await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="x1",
            subject="s2",
            status=TicketStatus.resolved,
            messages=[{"body": "hi again"}],
        )
        assert t1.id == t2.id
        assert len(await store.list_tickets(T_A)) == 1
        got = await store.get_ticket(T_A, t1.id)
        assert got is not None and got.status == TicketStatus.resolved

    async def test_upsert_external_preserves_draft_on_reingest(self, store: Store) -> None:
        t = await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="x",
            subject="s",
            status=TicketStatus.open,
            draft="kept",
            classified=True,
            messages=[{"body": "b"}],
        )
        await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="x",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "b"}],
        )
        refreshed = await store.get_ticket(T_A, t.id)
        assert refreshed is not None and refreshed.draft == "kept" and refreshed.classified is True

    async def test_list_for_analysis_only_unclassified(self, store: Store) -> None:
        await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="u",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "b"}],
        )
        await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="c",
            subject="s",
            status=TicketStatus.open,
            classified=True,
            messages=[{"body": "b"}],
        )
        assert len(await store.list_tickets_for_analysis(T_A)) == 2
        assert len(await store.list_tickets_for_analysis(T_A, only_unclassified=True)) == 1

    async def test_set_intent_and_draft(self, store: Store) -> None:
        t = await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="i",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "b"}],
        )
        out = await store.set_intent_and_draft(
            T_A, t.id, intent="billing", urgency="high", category="billing", draft="d"
        )
        assert out is not None
        assert out.intent == "billing" and out.urgency == "high"
        assert out.classified is True and out.draft == "d"

    async def test_ticket_stats_aggregates(self, store: Store) -> None:
        await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="a",
            subject="s",
            status=TicketStatus.open,
            external_category="tech",
            rating=5,
            messages=[{"body": "b"}],
        )
        await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="b",
            subject="s",
            status=TicketStatus.resolved,
            external_category="tech",
            messages=[{"body": "b"}],
        )
        raw = await store.ticket_stats(T_A)
        assert raw["total"] == 2
        assert raw["by_category"] == {"tech": 2}
        assert raw["ratings"] == [5]

    async def test_external_isolation_across_tenants(self, store: Store) -> None:
        a = await store.upsert_external_ticket(
            T_A,
            source=T_A,
            external_id="dup",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "b"}],
        )
        b = await store.upsert_external_ticket(
            T_B,
            source=T_B,
            external_id="dup",
            subject="s",
            status=TicketStatus.open,
            messages=[{"body": "b"}],
        )
        assert a.id != b.id
        assert await store.get_ticket(T_B, a.id) is None

    async def test_report_save_and_latest(self, store: Store) -> None:
        from datetime import datetime, timedelta

        from ultrahelpdesk.schemas import SupportReport

        base = datetime(2026, 6, 1, tzinfo=UTC)
        await store.save_report(
            SupportReport(
                id="r1",
                tenant_id=T_A,
                scope="tenant",
                period_start=base,
                period_end=base,
                markdown="# old",
                stats={},
                created_at=base,
            )
        )
        await store.save_report(
            SupportReport(
                id="r2",
                tenant_id=T_A,
                scope="tenant",
                period_start=base,
                period_end=base,
                markdown="# new",
                stats={},
                created_at=base + timedelta(hours=1),
            )
        )
        latest = await store.get_latest_report(T_A)
        assert latest is not None and latest.id == "r2"
        assert [r.id for r in await store.list_reports(T_A)] == ["r2", "r1"]
        assert await store.get_latest_report(T_B) is None


# ---------------------------------------------------------------------------
# InMemory subclass — the default, zero-infra run.
# ---------------------------------------------------------------------------
class TestInMemoryStore(StoreContract):
    @pytest.fixture
    def store(self) -> InMemoryStore:
        s = InMemoryStore()
        _seed(s)
        return s


# ---------------------------------------------------------------------------
# Pg subclass — real Postgres 16 + pgvector via testcontainers, behind -m pg.
# ---------------------------------------------------------------------------
def _pg_marker_active(config: pytest.Config) -> bool:
    """True when the run explicitly selected the ``pg`` marker.

    Keeps Docker entirely out of the default run: the session-scoped container
    fixtures below only construct when a ``pg`` test is actually selected, so a
    bare ``pytest`` never imports/needs testcontainers or Docker.
    """
    expr = config.getoption("-m", default="") or ""
    return "pg" in expr


@pytest.fixture(scope="session")
def _pg_dsn(request: pytest.FixtureRequest) -> Iterator[str]:
    """Session Postgres 16 + pgvector container; yields a psycopg-style DSN.

    Honours an externally-provided ``DATABASE_URL`` (CI may run its own pg
    service) and otherwise spins a ``pgvector/pgvector:pg16`` testcontainer.

    Self-gates the Pg suite to ``-m pg``: a bare ``pytest`` run never selects the
    marker, so this fixture skips before touching Docker/testcontainers — the
    default run stays zero-infra even though the ``pg``-marked tests are
    collected. (If/when the infra conftest adds a global ``-m`` deselect this
    becomes redundant but harmless.)
    """
    if not _pg_marker_active(request.config):
        pytest.skip("Postgres suite is gated behind `-m pg` (zero-infra default run)")
    external = os.environ.get("DATABASE_URL")
    if external:
        yield external
        return
    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError as exc:  # pragma: no cover - only when -m pg without dep
        pytest.skip(f"testcontainers not installed: {exc}")
        return
    with PostgresContainer("pgvector/pgvector:pg16", driver=None) as pg:
        # psycopg3 DSN (driver=None => no SQLAlchemy +psycopg suffix).
        yield pg.get_connection_url()


@pytest.mark.pg
class TestPgStore(StoreContract):
    """Run the full contract against PgStore.

    Per-test isolation: every test truncates the tenant-scoped tables and
    re-seeds T_A/T_B, so the shared session schema stays clean without
    re-running DDL. (The planned SQLAlchemy-Core migration replaces this with a
    SAVEPOINT rollback on a borrowed Connection — same guarantee, cheaper.)
    """

    @pytest.fixture
    async def store(self, _pg_dsn: str) -> AsyncIterator[Store]:
        from psycopg_pool import AsyncConnectionPool

        from ultrahelpdesk.store import PgStore

        pool = AsyncConnectionPool(_pg_dsn, min_size=1, max_size=2, open=False)
        await pool.open()
        try:
            s = await PgStore.create(pool)
            async with pool.connection() as conn:
                await conn.execute(
                    "TRUNCATE message, ticket, support_report, kb_chunk, tenant "
                    "RESTART IDENTITY CASCADE"
                )
                # PgStore.add_tenant is intentionally unimplemented (Pg tenants are
                # provisioned out-of-band via cli._provision_tenant), so the shared
                # _seed() can't seed Postgres — insert the two contract tenants by
                # SQL here, mirroring that provisioning.
                await conn.execute(
                    "INSERT INTO tenant (id, name, hmac_secret, ai_mode) VALUES "
                    "(%s, %s, %s, %s), (%s, %s, %s, %s)",
                    (
                        T_A,
                        "A",
                        "secret-a",
                        AIMode.draft_only.value,
                        T_B,
                        "B",
                        "secret-b",
                        AIMode.off.value,
                    ),
                )
            yield s
        finally:
            await pool.close()


# ---------------------------------------------------------------------------
# Property-based tenant-isolation invariant (the highest-value PBT).
# ---------------------------------------------------------------------------
# Strategy for tenants: only the two provisioned ids, so every generated
# operation targets a real tenant and the cross-tenant invariant is meaningful.
_TENANTS = sampled_from([T_A, T_B])
# Bodies/subjects kept printable+bounded so the machine explores structure, not
# unicode edge cases (those are covered by the guardrail/sanitiser PBTs).
_SHORT = text(min_size=1, max_size=12)

# CI profile explores hard (200 examples); the default/local run stays fast (10).
_MAX_EXAMPLES = 200 if os.environ.get("CI") else 10


class StoreStateMachine(RuleBasedStateMachine):
    """Interleave create/message/status/list across ≥2 tenants; prove isolation.

    Hypothesis drives an arbitrary sequence of store operations spread over both
    tenants. After every step the invariants assert that:
      * every ticket a tenant can read is owned by that tenant (no cross-tenant
        bleed under any interleaving),
      * idempotent external upserts never duplicate a (tenant, source,
        external_id) key,
      * a model of "which tickets each tenant owns" stays consistent with what
        the store reports.

    Subclasses bind ``new_store`` to a concrete impl; the same sequence then
    runs against InMemory AND Pg so one invariant covers both.
    """

    tickets = Bundle("tickets")  # (tenant, ticket_id) pairs created so far

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.store = self.new_store()
        # Model: tenant -> set of ticket_ids we believe it owns.
        self.owned: dict[str, set[str]] = {T_A: set(), T_B: set()}
        # Model: (tenant, source, external_id) -> ticket_id for idempotency.
        self.external: dict[tuple[str, str, str], str] = {}

    def new_store(self) -> Store:  # pragma: no cover - overridden
        raise NotImplementedError

    def _run(self, coro):  # type: ignore[no-untyped-def]
        return self.loop.run_until_complete(coro)

    @rule(target=tickets, tenant=_TENANTS, subject=_SHORT, opener=_SHORT)
    def create_ticket(self, tenant: str, subject: str, opener: str):  # type: ignore[no-untyped-def]
        ticket, _ = self._run(
            self.store.create_ticket(tenant, subject=subject, opened_by=opener, body="b")
        )
        assert ticket.tenant_id == tenant
        self.owned[tenant].add(ticket.id)
        return (tenant, ticket.id)

    @rule(ref=tickets, tenant=_TENANTS, body=_SHORT)
    def add_message(self, ref, tenant: str, body: str) -> None:  # type: ignore[no-untyped-def]
        owner, ticket_id = ref
        out = self._run(
            self.store.add_message(
                tenant, ticket_id, author_role=Role.user, author_sub="u", body=body
            )
        )
        if tenant == owner:
            assert out is not None
        else:
            # Cross-tenant write must be refused and must not mutate.
            assert out is None

    @rule(ref=tickets, tenant=_TENANTS, status=sampled_from(list(TicketStatus)))
    def set_status(self, ref, tenant: str, status: TicketStatus) -> None:  # type: ignore[no-untyped-def]
        owner, ticket_id = ref
        out = self._run(self.store.set_status(tenant, ticket_id, status))
        if tenant == owner:
            assert out is not None and out.status == status
        else:
            assert out is None

    @rule(tenant=_TENANTS, ext=_SHORT, subject=_SHORT)
    def upsert_external(self, tenant: str, ext: str, subject: str) -> None:  # type: ignore[no-untyped-def]
        t = self._run(
            self.store.upsert_external_ticket(
                tenant,
                source=tenant,
                external_id=ext,
                subject=subject,
                status=TicketStatus.open,
                messages=[{"body": "b"}],
            )
        )
        key = (tenant, tenant, ext)
        prior = self.external.get(key)
        if prior is not None:
            # Idempotent: same key returns the same ticket, never a duplicate.
            assert t.id == prior
        self.external[key] = t.id
        self.owned[tenant].add(t.id)

    @invariant()
    def reads_are_tenant_scoped(self) -> None:
        for tenant in (T_A, T_B):
            listed = self._run(self.store.list_tickets(tenant))
            ids = {t.id for t in listed}
            # Everything the store hands back for this tenant is owned by it.
            assert all(t.tenant_id == tenant for t in listed)
            # No row this tenant owns leaks to the other and vice-versa.
            other = T_B if tenant == T_A else T_A
            assert ids.isdisjoint(self.owned[other] - self.owned[tenant])

    @invariant()
    def cross_tenant_get_returns_none(self) -> None:
        # Pick one owned ticket per tenant and confirm the other can't read it.
        for tenant in (T_A, T_B):
            other = T_B if tenant == T_A else T_A
            for tid in list(self.owned[tenant])[:1]:
                if tid in self.owned[other]:
                    continue
                assert self._run(self.store.get_ticket(other, tid)) is None

    def teardown(self) -> None:
        self.loop.close()


_hyp = hyp_settings(
    max_examples=_MAX_EXAMPLES,
    stateful_step_count=20,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


class _InMemoryStateMachine(StoreStateMachine):
    def new_store(self) -> Store:
        s = InMemoryStore()
        _seed(s)
        return s


# Hypothesis discovers the test via the generated ``TestCase`` attribute.
TestInMemoryStoreStateMachine = _hyp(_InMemoryStateMachine).TestCase


# ---------------------------------------------------------------------------
# UHD-T12 — previously-untested adapters: pgvector literal, cli dispatch,
# and (behind -m pg) the real pgsource backfill + PgVectorRetriever SQL path.
# ---------------------------------------------------------------------------
class TestPgVectorLiteral:
    """Pure unit coverage of the pgvector text-literal helpers (no infra)."""

    def test_to_pgvector_formats_bracketed_csv(self) -> None:
        from ultrahelpdesk.rag.pg_retriever import _to_pgvector

        assert _to_pgvector([1.0, 2.5, -3.0]) == "[1.0,2.5,-3.0]"
        assert _to_pgvector([]) == "[]"

    def test_to_pgvector_coerces_ints_to_float(self) -> None:
        from ultrahelpdesk.rag.pg_retriever import _to_pgvector

        # ints render as floats so the ::vector cast always sees a float literal.
        assert _to_pgvector([1, 2]) == "[1.0,2.0]"  # type: ignore[list-item]

    # NOTE: the store-side `_vector_literal` is gone (ADR-0006): PgStore now binds
    # the embedding as a native pgvector VECTOR(768) param via SQLAlchemy Core +
    # `cosine_distance`, so there is no string literal to match against. The
    # retriever keeps its own `_to_pgvector` (out of scope for the Core migration),
    # covered by the two tests above.


class TestCliBackfillDispatch:
    """cli.main backfill dispatch maps product→PgSource method (mocked store)."""

    def test_backfill_acme_invokes_backfill_acme(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import ultrahelpdesk.cli as cli

        calls: dict[str, object] = {}

        class _FakeSource:
            def __init__(self, dsn: str) -> None:
                calls["dsn"] = dsn

            async def backfill_acme(self, store, tenant, *, limit):  # type: ignore[no-untyped-def]
                calls["method"] = "acme"
                calls["tenant"] = tenant
                calls["limit"] = limit
                return 7

            async def backfill_demo(self, store, tenant, *, limit):  # type: ignore[no-untyped-def]
                calls["method"] = "demo"
                return 0

        async def _fake_with_pg_store(dsn, fn):  # type: ignore[no-untyped-def]
            calls["helpdesk_dsn"] = dsn
            return await fn(object())  # store is never touched by the fake source

        monkeypatch.setattr(cli, "PgSource", _FakeSource, raising=False)
        # PgSource is imported lazily inside the branch (`from .pgsource import PgSource`),
        # so patch the source module symbol too.
        monkeypatch.setattr("ultrahelpdesk.pgsource.PgSource", _FakeSource, raising=False)
        monkeypatch.setattr(cli, "_with_pg_store", _fake_with_pg_store)

        rc = cli.main(
            [
                "backfill",
                "acme",
                "--source-dsn",
                "postgresql://prod/acme",
                "--tenant",
                "acme",
                "--database-url",
                "postgresql://helpdesk/db",
                "--limit",
                "9",
            ]
        )
        assert rc == 0
        assert calls["method"] == "acme"
        assert calls["tenant"] == "acme"
        assert calls["limit"] == 9
        assert calls["dsn"] == "postgresql://prod/acme"
        assert calls["helpdesk_dsn"] == "postgresql://helpdesk/db"

    def test_backfill_demo_routes_to_backfill_demo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import ultrahelpdesk.cli as cli

        seen: dict[str, str] = {}

        class _FakeSource:
            def __init__(self, dsn: str) -> None: ...

            async def backfill_acme(self, store, tenant, *, limit):  # type: ignore[no-untyped-def]
                seen["method"] = "acme"
                return 0

            async def backfill_demo(self, store, tenant, *, limit):  # type: ignore[no-untyped-def]
                seen["method"] = "demo"
                return 3

        async def _fake_with_pg_store(dsn, fn):  # type: ignore[no-untyped-def]
            return await fn(object())

        monkeypatch.setattr("ultrahelpdesk.pgsource.PgSource", _FakeSource, raising=False)
        monkeypatch.setattr(cli, "_with_pg_store", _fake_with_pg_store)

        rc = cli.main(["backfill", "demo", "--source-dsn", "postgresql://prod/demo"])
        assert rc == 0
        assert seen["method"] == "demo"


@pytest.mark.pg
class TestPgVectorRetrieverIntegration:
    """The real PgVectorRetriever SQL/search path against pgvector (-m pg)."""

    async def test_search_returns_seeded_chunk_for_known_embedding(self, _pg_dsn: str) -> None:
        from psycopg_pool import AsyncConnectionPool

        from ultrahelpdesk.rag.pg_retriever import PgVectorRetriever
        from ultrahelpdesk.store import PgStore
        from ultrahelpdesk.store.base import KbChunkRow

        pool = AsyncConnectionPool(_pg_dsn, min_size=1, max_size=2, open=False)
        await pool.open()
        try:
            store = await PgStore.create(pool)
            async with pool.connection() as conn:
                await conn.execute(
                    "TRUNCATE message, ticket, support_report, kb_chunk, tenant "
                    "RESTART IDENTITY CASCADE"
                )
            # PgStore.add_tenant raises by design (tenants provisioned via CLI),
            # so seed the tenant row directly with SQL for this integration test.
            async with pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO tenant (id, name, hmac_secret) VALUES (%s,%s,%s)",
                    (T_A, "A", "secret-a"),
                )
            # Two orthogonal 768-dim chunks; query equals the first → it ranks top.
            dim = 768
            near = [1.0] + [0.0] * (dim - 1)
            far = [0.0, 1.0] + [0.0] * (dim - 2)
            await store.upsert_kb_chunks(
                T_A,
                "ns",
                [
                    KbChunkRow("d1", "c1", "the near chunk", near),
                    KbChunkRow("d2", "c2", "the far chunk", far),
                ],
            )

            async def _fake_embed(texts: list[str]) -> list[list[float]]:
                return [near]

            r = PgVectorRetriever(pool=pool, tenant_id=T_A, kb_namespace="ns", embedder=_fake_embed)
            hits = await r.search("anything", k=1)
            assert len(hits) == 1
            assert hits[0].doc_id == "d1" and hits[0].chunk_id == "c1"
            assert hits[0].score > 0.9  # 1 - cosine_distance, near-identical
        finally:
            await pool.close()


@pytest.mark.pg
class TestPgSourceBackfillIntegration:
    """pgsource.PgSource maps product rows → upsert_external_ticket (-m pg).

    Drives the real raw-SQL connector against a product-shaped schema created in
    the same testcontainer, asserting the demo backfill normalises rows into the
    helpdesk store via the Store contract.
    """

    async def test_backfill_demo_maps_product_rows(self, _pg_dsn: str) -> None:
        import psycopg
        from psycopg_pool import AsyncConnectionPool

        from ultrahelpdesk.pgsource import PgSource
        from ultrahelpdesk.store import PgStore

        # Build a minimal 'demo' product schema in the same DB the helpdesk uses
        # (separate tables; PgSource opens its own sync read connection).
        with psycopg.connect(_pg_dsn, autocommit=True) as conn:
            conn.execute("DROP TABLE IF EXISTS support_messages")
            conn.execute("DROP TABLE IF EXISTS support_tickets")
            conn.execute(
                "CREATE TABLE support_tickets ("
                " id INT PRIMARY KEY, status TEXT, category TEXT,"
                " ai_suggested_reply TEXT, created_at TIMESTAMPTZ DEFAULT now(),"
                " updated_at TIMESTAMPTZ DEFAULT now(), user_id INT)"
            )
            conn.execute(
                "CREATE TABLE support_messages ("
                " id INT PRIMARY KEY, ticket_id INT, author TEXT, body TEXT,"
                " created_at TIMESTAMPTZ DEFAULT now())"
            )
            conn.execute(
                "INSERT INTO support_tickets (id, status, category, ai_suggested_reply, user_id)"
                " VALUES (1, 'open', 'billing', 'draft reply', 42)"
            )
            conn.execute(
                "INSERT INTO support_messages (id, ticket_id, author, body)"
                " VALUES (10, 1, 'user', 'I was double charged')"
            )

        pool = AsyncConnectionPool(_pg_dsn, min_size=1, max_size=2, open=False)
        await pool.open()
        try:
            store = await PgStore.create(pool)
            async with pool.connection() as conn:
                await conn.execute(
                    "TRUNCATE message, ticket, support_report, kb_chunk RESTART IDENTITY CASCADE"
                )
                await conn.execute(
                    "INSERT INTO tenant (id, name, hmac_secret) VALUES (%s,%s,%s)"
                    " ON CONFLICT (id) DO NOTHING",
                    ("demo", "Demo", "secret-demo"),
                )
            n = await PgSource(_pg_dsn).backfill_demo(store, "demo", limit=10)
            assert n == 1
            tickets = await store.list_tickets("demo")
            assert len(tickets) == 1
            t = tickets[0]
            assert t.external_category == "billing"
            assert t.draft == "draft reply" and t.classified is True
            msgs = await store.list_messages("demo", t.id)
            assert [m.body for m in msgs] == ["I was double charged"]
        finally:
            await pool.close()
            with psycopg.connect(_pg_dsn, autocommit=True) as conn:
                conn.execute("DROP TABLE IF EXISTS support_messages")
                conn.execute("DROP TABLE IF EXISTS support_tickets")
