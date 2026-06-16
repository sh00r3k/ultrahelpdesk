"""ultrahelpdesk CLI: serve | tenant add | ingest | eval | analyze | insights | backfill."""

from __future__ import annotations

import argparse
import secrets
import sys

import psycopg

from .config import AIMode, settings
from .store import PgStore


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
    """
    mode = AIMode(ai_mode)  # validate against the enum (raises ValueError otherwise)
    ns = kb_namespace if kb_namespace is not None else tenant_id
    PgStore(dsn).init_schema()  # ensure tables exist before insert
    with psycopg.connect(dsn, autocommit=True) as conn:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ultrahelpdesk")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="Run the REST + MCP server")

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

        uvicorn.run("ultrahelpdesk.api:app", host="0.0.0.0", port=8000)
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
        print(f"[tenant add] HMAC_SECRET={secret}")
        print("[tenant add] store this secret host-side; the host signs HS256 tokens with it.")
        return 0

    if args.cmd == "kb-ingest":
        import json

        from .kb_ingest import ingest_entries

        dsn = args.database_url or settings.database_url
        store = PgStore(dsn)
        store.init_schema()
        with open(args.file, encoding="utf-8") as fh:
            doc = json.load(fh)
        ns = args.kb_namespace or doc.get("kb_namespace") or args.tenant
        entries = doc.get("entries", [])
        result = ingest_entries(store, args.tenant, ns, entries)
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
        store = PgStore(dsn)
        store.init_schema()
        root = Path(args.path)
        files = sorted(root.rglob("*.md")) if root.is_dir() else [root]
        entries = [
            {"doc_id": f.stem, "text": f.read_text(encoding="utf-8")} for f in files if f.is_file()
        ]
        # Namespace defaults to the directory name; override via env-provisioned
        # tenant kb_namespace by using `kb-ingest` instead when that matters.
        ns = root.name if root.is_dir() else root.stem
        result = ingest_entries(store, ns, ns, entries)
        print(f"[ingest] ns={ns} files={len(entries)} chunks={result['chunks']}")
        print(json.dumps(result))
        return 0

    if args.cmd == "eval":
        from ultrahelpdesk.eval.run import run_eval

        return run_eval()

    if args.cmd == "analyze":
        from .analysis import analyze_tenant

        dsn = args.database_url or settings.database_url
        store = PgStore(dsn)
        store.init_schema()
        done = analyze_tenant(store, args.tenant, limit=args.limit)
        print(f"[analyze] tenant={args.tenant} classified={done}")
        return 0

    if args.cmd == "insights":
        from .api import _parse_period_days
        from .insights import generate_insights

        dsn = args.database_url or settings.database_url
        store = PgStore(dsn)
        store.init_schema()
        report = generate_insights(store, args.tenant, period_days=_parse_period_days(args.period))
        print(f"[insights] tenant={args.tenant} report={report.id}")
        print(report.markdown)
        return 0

    if args.cmd == "backfill":
        from .pgsource import PgSource

        dsn = args.database_url or settings.database_url
        store = PgStore(dsn)
        store.init_schema()
        src = PgSource(args.source_dsn)
        tenant = args.tenant or args.product
        if args.product == "acme":
            n = src.backfill_acme(store, tenant, limit=args.limit)
        else:
            n = src.backfill_demo(store, tenant, limit=args.limit)
        print(f"[backfill] product={args.product} tenant={tenant} tickets={n}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
