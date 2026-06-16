# ADR-0001 — Host-token auth (the host owns identity)

Status: Accepted · Date: 2026-06-13

## Context

ultrahelpdesk is an embeddable widget, not a standalone app. The host site
already has its own user identity and login. Re-implementing auth here would
duplicate identity, create a second credential store, and break the "drop-in
widget" promise.

## Decision

The **host mints, the agent only verifies.** The host signs a short-lived
HS256 JWT asserting `{iss=tenant, sub, role, exp}` (optionally `aud`) with a
per-tenant HMAC secret that ultrahelpdesk stores. Every request carries this
token; the agent verifies the signature against the tenant's secret and trusts
the asserted `role` (`user` | `manager`) and `tenant`. Cross-tenant `/admin/*`
routes are gated by a **separate ops token**, never a tenant token.

Per-tenant secrets are provisioned out-of-band (`helpdesk tenant add`) and must
be ≥32 bytes (SEC-03). When `aud` is configured it is required and verified;
otherwise the audience check is skipped (optional by design).

## Consequences

- No login/session/password code in this repo.
- A leaked tenant secret is blast-radius-limited to that one tenant.
- The host must keep clocks roughly in sync (`exp` is enforced).

See also: `auth.py`, `docs/vision.md`, `docs/decision-log.md`.
