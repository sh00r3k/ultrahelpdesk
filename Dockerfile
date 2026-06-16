# helpdesk — production image.
# Built ON the fleet toolkit `agentkit`, vendored at vendor/agentkit (installed
# first below so pip resolves the dependency locally, not from PyPI). Build
# context is the repo root:  docker build -t helpdesk .
#
# Request/response HTTP agent; serve behind your own reverse proxy/TLS.
#
# Frontend: the React/Vite/Tailwind SPA (user widget + staff console) in
# frontend/ is built here and served at /widget + /staff. If static/ is absent
# at runtime, FastAPI falls back to a demo page.

# --- frontend build stage --------------------------------------------------
# Builds the SPA into src/ultrahelpdesk/static/{widget,staff,assets}, which the
# python image copies in so FastAPI serves it. Built here (not committed) so a
# clone needs no Node toolchain and the bundle always matches the source.
# Digest-pinned for reproducible builds (F11). Refresh the digest deliberately
# when bumping the base image; the tag is kept for human readability.
FROM node:20-slim@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0 AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
# vite outDir is ../src/ultrahelpdesk/static (relative to frontend/), so the
# build writes outside /fe; create the target's parent and let vite emit there.
RUN mkdir -p /src/ultrahelpdesk && npm run build
# After build, the bundle sits at /src/ultrahelpdesk/static.

FROM python:3.12-slim@sha256:d764629ce0ddd8c71fd371e9901efb324a95789d2315a47db7e4d27e78f1b0e9 AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Vendored fleet toolkit. Install it FIRST so the `agentkit` dependency in
# pyproject resolves to this local package instead of being fetched from PyPI.
COPY vendor/agentkit /tmp/agentkit
RUN pip install /tmp/agentkit

COPY pyproject.toml README.md ./
COPY src ./src
# Built SPA from the frontend stage, dropped into the package tree so api.py
# serves it (and `pip install .` ships it in the wheel if pyproject globs it).
COPY --from=frontend /src/ultrahelpdesk/static ./src/ultrahelpdesk/static
RUN pip install .

RUN useradd -m -u 10001 agent
USER agent

EXPOSE 8000
# Shell-free probe using the stdlib (no curl install needed) — keeps the image
# minimal and drops curl's attack surface (F11).
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"]

# Recommended runtime hardening (compose/run):
#   read_only: true, tmpfs: [/tmp], security_opt: [no-new-privileges:true],
#   cap_drop: [ALL]. The container already runs as non-root uid 10001.
#
# `helpdesk` console script; `serve` runs uvicorn on settings.host:settings.port.
CMD ["helpdesk", "serve"]
