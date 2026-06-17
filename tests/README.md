# Tests

The default suite is **zero-infra**: `InMemoryStore`, a fake async LLM
`invoke`, and in-test HS256 JWTs. No Postgres and no API key required.

```bash
uv run pytest -q            # default run, deselects -m pg
```

## Postgres parity gate (`-m pg`)

The `-m pg` contract suite runs the Store contract against a **real**
`pgvector/pgvector:pg16` instance via [testcontainers](https://testcontainers.com/),
so it's the parity gate that proves the SQLAlchemy `PgStore` matches the
in-memory store. It's deselected by default and only runs when you opt in.

```bash
uv run pytest -m pg -q
```

In CI this runs in the `pg-integration` job (`.github/workflows/ci.yml`) on
`ubuntu-latest`, which has a rootful Docker daemon — testcontainers (including
its ryuk reaper) work out of the box, so **no env overrides are needed there**.

### Running `-m pg` locally with rootless podman

If your machine uses **rootless podman** instead of Docker, point
testcontainers at the podman socket and disable the ryuk reaper (ryuk needs
privileges rootless podman doesn't grant):

```bash
# 1. make sure the user podman socket is up
systemctl --user start podman.socket

# 2. run the pg suite against podman, ryuk off
DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/podman/podman.sock" \
TESTCONTAINERS_RYUK_DISABLED=true \
  uv run pytest -m pg -q
```

- `DOCKER_HOST` — routes the Docker API client (which testcontainers uses) to
  the rootless podman socket.
- `TESTCONTAINERS_RYUK_DISABLED=true` — skips the ryuk container that cleans up
  test containers; rootless podman can't run it. Containers are still torn down
  by the `PostgresContainer` context manager, so leaks are unlikely, but
  `podman ps -a` after a crash is worth a glance.

With rootful Docker locally, drop both env vars — it behaves like CI.
