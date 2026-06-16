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
FROM node:20-slim AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
# vite outDir is ../src/ultrahelpdesk/static (relative to frontend/), so the
# build writes outside /fe; create the target's parent and let vite emit there.
RUN mkdir -p /src/ultrahelpdesk && npm run build
# After build, the bundle sits at /src/ultrahelpdesk/static.

FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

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
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/healthz || exit 1

# `helpdesk` console script; `serve` runs uvicorn on 0.0.0.0:8000.
CMD ["helpdesk", "serve"]
