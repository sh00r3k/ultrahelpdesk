"""ultrahelpdesk CLI: serve | tenant add | ingest | eval | analyze | insights | backfill."""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, TypeVar

import psycopg

from .config import AIMode, settings
from .store import PgStore
from .store.pg import provision_schema_sync

if TYPE_CHECKING:
    from .schemas import SupportReport

_R = TypeVar("_R")


def _provision_tenant(
    dsn: str,
    tenant_id: str,
    *,
    name: str,
    ai_mode: str,
    kb_namespace: str | None,
    hmac_secret: str | None,
) -> tuple[str, str]:
    """Insert (or update) a tenant row and return (tenant_id, hmac_secret).

    The HMAC secret is generated here if not supplied and PRINTED once — the host
    stores it in its own secret store and signs per-tenant HS256 tokens with it;
    the helpdesk only verifies. Idempotent: re-running keeps the existing secret
    unless a new one is explicitly passed. Parameterized SQL only.

    Synchronous one-off (an operator command, not on a server loop): it opens a
    single sync psycopg connection, ensures the schema exists, and upserts the row.
    """
    mode = AIMode(ai_mode)  # validate against the enum (raises ValueError otherwise)
    # SEC-03: a host-supplied HMAC secret must be strong enough to sign HS256
    # tokens. Generated secrets (token_urlsafe(48)) are always long enough; only
    # an explicitly-passed --hmac-secret can be too short, so reject it loudly.
    min_secret_bytes = 32
    if hmac_secret is not None and len(hmac_secret.encode("utf-8")) < min_secret_bytes:
        raise ValueError(
            f"--hmac-secret must be >= {min_secret_bytes} bytes (got "
            f"{len(hmac_secret.encode('utf-8'))}); use a stronger secret."
        )
    ns = kb_namespace if kb_namespace is not None else tenant_id
    with psycopg.connect(dsn, autocommit=True) as conn:
        provision_schema_sync(conn)  # ensure tables exist before insert (idempotent)
        existing = conn.execute(
            "SELECT hmac_secret FROM tenant WHERE id = %s", (tenant_id,)
        ).fetchone()
        secret = hmac_secret or (existing[0] if existing else secrets.token_urlsafe(48))
        conn.execute(
            "INSERT INTO tenant (id, name, hmac_secret, ai_mode, kb_namespace)"
            " VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE SET"
            "   name = EXCLUDED.name,"
            "   hmac_secret = EXCLUDED.hmac_secret,"
            "   ai_mode = EXCLUDED.ai_mode,"
            "   kb_namespace = EXCLUDED.kb_namespace",
            (tenant_id, name, secret, mode.value, ns),
        )
    return tenant_id, secret


async def _with_pg_store(dsn: str, fn: Callable[[PgStore], Awaitable[_R]]) -> _R:
    """Open an async pool for `dsn`, build a PgStore, run `await fn(store)`.

    Used by the CLI commands that drive the now-async store/analysis/insights/
    ingest pipelines off any server loop. The pool is opened for the command's
    duration only and closed on exit."""
    from types import SimpleNamespace

    from agentkit.db import pg_pool

    async with pg_pool(SimpleNamespace(database_url=dsn, database_name="helpdesk")) as pool:
        store = await PgStore.create(pool)
        return await fn(store)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ultrahelpdesk")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="Run the REST API server")

    p_tenant = sub.add_parser("tenant", help="Manage tenants")
    tsub = p_tenant.add_subparsers(dest="tenant_cmd", required=True)
    p_add = tsub.add_parser("add", help="Provision a tenant (row + HMAC secret)")
    p_add.add_argument("tenant_id", help="Tenant id (used as token `iss`)")
    p_add.add_argument("--name", default=None, help="Display name (default: tenant_id)")
    p_add.add_argument(
        "--ai-mode",
        default=AIMode.draft_only.value,
        choices=[m.value for m in AIMode],
        help="off | draft_only | autoresolve (default: draft_only)",
    )
    p_add.add_argument(
        "--kb-namespace",
        default=None,
        help="RAG namespace isolating this tenant's KB (default: tenant_id)",
    )
    p_add.add_argument(
        "--hmac-secret",
        default=None,
        help="Use this secret instead of generating one (e.g. rotating a known key)",
    )
    p_add.add_argument(
        "--database-url",
        default=None,
        help="Override settings.database_url (DSN of the `helpdesk` DB)",
    )

    p_ingest = sub.add_parser("ingest", help="Build the KB from a directory of docs")
    p_ingest.add_argument("path")

    p_kb = sub.add_parser(
        "kb-ingest", help="Chunk+embed+upsert KB entries from a JSON file into pgvector"
    )
    p_kb.add_argument("--tenant", required=True, help="helpdesk tenant id")
    p_kb.add_argument("--file", required=True, help="JSON: {kb_namespace?, entries:[...]}")
    p_kb.add_argument(
        "--kb-namespace",
        default=None,
        help="Override the namespace (default: file's kb_namespace, else tenant id)",
    )
    p_kb.add_argument("--database-url", default=None)

    sub.add_parser("eval", help="Run the offline eval suite")

    # --- support-intelligence ---------------------------------------------
    p_analyze = sub.add_parser(
        "analyze", help="Draft+intent batch over a tenant's ingested tickets"
    )
    p_analyze.add_argument("--tenant", required=True)
    p_analyze.add_argument("--limit", type=int, default=200)
    p_analyze.add_argument("--database-url", default=None)

    p_insights = sub.add_parser("insights", help="Generate + persist an LLM insights report")
    p_insights.add_argument("--tenant", required=True)
    p_insights.add_argument("--period", default="30d", help="e.g. 30d, 7d, 4w")
    p_insights.add_argument("--database-url", default=None)

    p_backfill = sub.add_parser(
        "backfill", help="Bulk backfill from a product DB (fallback to the webhook)"
    )
    p_backfill.add_argument("product", choices=["acme", "demo"])
    p_backfill.add_argument("--source-dsn", required=True, help="read-only DSN of the product DB")
    p_backfill.add_argument(
        "--tenant", default=None, help="helpdesk tenant (default: product name)"
    )
    p_backfill.add_argument("--limit", type=int, default=5000)
    p_backfill.add_argument("--database-url", default=None, help="helpdesk DB DSN")

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        # Bind from settings (HOST/PORT/WEB_CONCURRENCY) so the documented env
        # knobs actually take effect; defaults stay 0.0.0.0:8000, 1 worker.
        # workers>1 requires the import-string form (uvicorn forks the app).
        uvicorn.run(
            "ultrahelpdesk.api:app",
            host=settings.host,
            port=settings.port,
            workers=settings.web_concurrency,
        )
        return 0

    if args.cmd == "tenant" and args.tenant_cmd == "add":
        dsn = args.database_url or settings.database_url
        try:
            tid, secret = _provision_tenant(
                dsn,
                args.tenant_id,
                name=args.name or args.tenant_id,
                ai_mode=args.ai_mode,
                kb_namespace=args.kb_namespace,
                hmac_secret=args.hmac_secret,
            )
        except ValueError as exc:
            print(f"[tenant add] error: {exc}", file=sys.stderr)
            return 2
        print(f"[tenant add] provisioned tenant {tid!r} (ai_mode={args.ai_mode})")
        # SEC-12: the freshly minted HMAC secret is sensitive. Only print it to an
        # interactive TTY (one-time provisioning by an operator); when stdout is a
        # pipe/log (CI, redirected output) suppress it so it never lands in logs.
        if sys.stdout.isatty():
            print(f"[tenant add] HMAC_SECRET={secret}")
            print("[tenant add] store this secret host-side; the host signs HS256 tokens with it.")
        else:
            print(
                "[tenant add] HMAC_SECRET withheld (stdout is not a TTY); "
                "re-run interactively to reveal it, or pass --hmac-secret.",
                file=sys.stderr,
            )
        return 0

    if args.cmd == "kb-ingest":
        import json
        from pathlib import Path

        from .kb_ingest import ingest_entries

        dsn = args.database_url or settings.database_url
        with Path(args.file).open(encoding="utf-8") as fh:
            doc = json.load(fh)
        ns = args.kb_namespace or doc.get("kb_namespace") or args.tenant
        entries = doc.get("entries", [])

        async def _run_kb_ingest(store: PgStore) -> dict[str, int]:
            return await ingest_entries(store, args.tenant, ns, entries)

        result = asyncio.run(_with_pg_store(dsn, _run_kb_ingest))
        print(
            f"[kb-ingest] tenant={args.tenant} ns={ns} "
            f"docs={result['docs']} chunks={result['chunks']} upserted={result['upserted']}"
        )
        return 0

    if args.cmd == "ingest":
        # Markdown/plain-text directory → paragraph chunks → embed (Ollama) →
        # upsert into kb_chunk. For FAQ/JSON sources use `kb-ingest --file`.
        import json
        from pathlib import Path

        from .kb_ingest import ingest_entries

        dsn = settings.database_url
        root = Path(args.path)
        files = sorted(root.rglob("*.md")) if root.is_dir() else [root]
        entries = [
            {"doc_id": f.stem, "text": f.read_text(encoding="utf-8")} for f in files if f.is_file()
        ]
        # Namespace defaults to the directory name; override via env-provisioned
        # tenant kb_namespace by using `kb-ingest` instead when that matters.
        ns = root.name if root.is_dir() else root.stem

        async def _run_ingest(store: PgStore) -> dict[str, int]:
            return await ingest_entries(store, ns, ns, entries)

        result = asyncio.run(_with_pg_store(dsn, _run_ingest))
        print(f"[ingest] ns={ns} files={len(entries)} chunks={result['chunks']}")
        print(json.dumps(result))
        return 0

    if args.cmd == "eval":
        from ultrahelpdesk.eval.run import run_eval

        exit_code: int = run_eval()
        return exit_code

    if args.cmd == "analyze":
        from .analysis import analyze_tenant

        dsn = args.database_url or settings.database_url

        async def _run_analyze(store: PgStore) -> int:
            return await analyze_tenant(store, args.tenant, limit=args.limit, pool=store.pool)

        done = asyncio.run(_with_pg_store(dsn, _run_analyze))
        print(f"[analyze] tenant={args.tenant} classified={done}")
        return 0

    if args.cmd == "insights":
        from .api import _parse_period_days
        from .insights import generate_insights

        dsn = args.database_url or settings.database_url

        async def _run_insights(store: PgStore) -> SupportReport:
            return await generate_insights(
                store, args.tenant, period_days=_parse_period_days(args.period)
            )

        report = asyncio.run(_with_pg_store(dsn, _run_insights))
        print(f"[insights] tenant={args.tenant} report={report.id}")
        print(report.markdown)
        return 0

    if args.cmd == "backfill":
        from .pgsource import PgSource

        dsn = args.database_url or settings.database_url
        src = PgSource(args.source_dsn)
        tenant = args.tenant or args.product

        async def _run_backfill(store: PgStore) -> int:
            if args.product == "acme":
                return await src.backfill_acme(store, tenant, limit=args.limit)
            return await src.backfill_demo(store, tenant, limit=args.limit)

        n = asyncio.run(_with_pg_store(dsn, _run_backfill))
        print(f"[backfill] product={args.product} tenant={tenant} tickets={n}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
