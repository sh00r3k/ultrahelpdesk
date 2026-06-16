"""Static SPA serving for the agent-served frontend (widget + staff console).

The React/Vite/Tailwind bundle is built at deploy time into
src/ultrahelpdesk/static/{widget,staff}/index.html (+ /assets). It is ABSENT in
the test tree, so these tests pin the graceful fallbacks the api.py mounts
guarantee when no bundle is present:

  * GET /widget/embed.js always serves the embed loader (iframe injector).
  * GET /widget/ falls back to the vanilla demo page when unbuilt.
  * GET /staff/ 404s when unbuilt (no vanilla fallback for the console).
  * GET /favicon.ico 404s when the build root has none.

When a bundle IS present (we fabricate a tiny one in a temp static dir and point
the module's _STATIC_DIR at it) the built index.html is served instead. The
existing 253-test suite never builds a bundle, so its widget assertions still hit
the demo-page fallback — additive, nothing breaks.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ultrahelpdesk import api


def _client() -> TestClient:
    return TestClient(api.app)


def test_embed_js_is_loader() -> None:
    r = _client().get("/widget/embed.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    # The loader injects an iframe of the built widget and hands base+token via
    # the URL hash (never a server-visible query/log).
    assert "uhd-frame" in r.text
    assert "#uhd_base=" in r.text


def test_widget_falls_back_to_demo_when_unbuilt() -> None:
    # No static/ bundle in the test tree -> the demo/health page is served.
    r = _client().get("/widget/")
    assert r.status_code == 200
    assert "ultrahelpdesk widget" in r.text


def test_staff_404_when_unbuilt() -> None:
    r = _client().get("/staff/")
    assert r.status_code == 404


def test_favicon_404_when_absent() -> None:
    r = _client().get("/favicon.ico")
    assert r.status_code == 404


def test_widget_serves_built_index_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fabricate a built bundle and point the module's static dir at it.
    static = tmp_path / "static"
    (static / "widget").mkdir(parents=True)
    (static / "staff").mkdir(parents=True)
    (static / "widget" / "index.html").write_text(
        "<!doctype html><title>built widget</title><div id=root></div>", encoding="utf-8"
    )
    (static / "staff" / "index.html").write_text(
        "<!doctype html><title>built staff</title><div id=root></div>", encoding="utf-8"
    )
    monkeypatch.setattr(api, "_STATIC_DIR", static)
    c = _client()
    rw = c.get("/widget/")
    assert rw.status_code == 200
    assert "built widget" in rw.text
    rs = c.get("/staff/")
    assert rs.status_code == 200
    assert "built staff" in rs.text
