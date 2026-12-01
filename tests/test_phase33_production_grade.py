"""Phase 33 tests: modular API routers, CORS, rate limiting, short-lived ws_token, and DB isolation."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

import app.api.main as main_mod
from app.api.ws_tokens import clear_ws_tokens, consume_ws_token, issue_ws_token
from app.services.rate_limiter import _DEFAULT_LIMITER


def test_01_modular_routers_mounted_and_reexports_preserved():
    """Verify modular routers are mounted and legacy main.py exports remain intact."""
    route_paths = {getattr(r, "path", "") for r in main_mod.app.routes}
    for expected in (
        "/health",
        "/system/health",
        "/metrics",
        "/query",
        "/sql",
        "/datasets",
        "/ml/analyze",
        "/relationships",
        "/ws-token",
        "/ws/events",
    ):
        assert expected in route_paths, f"Missing expected route: {expected}"

    assert hasattr(main_mod, "UPLOAD_JOBS")
    assert hasattr(main_mod, "UPLOAD_PREVIEWS")
    assert hasattr(main_mod, "validate_deployment_security")
    assert hasattr(main_mod, "DataPilotApp")


def test_02_test_db_isolation_never_uses_repo_data_duckdb():
    """Verify conftest.py isolates DUCKDB_PATH away from ./data/datapilot.duckdb."""
    db_path = Path(os.environ["DUCKDB_PATH"]).resolve()
    repo_db = Path("data/datapilot.duckdb").resolve()
    assert db_path != repo_db
    assert "datapilot.duckdb" not in str(db_path) or "pytest" in str(db_path).lower()


def test_03_cors_allows_configured_origin_and_blocks_wildcard(monkeypatch):
    """Verify CORSMiddleware allows configured origins without wildcard '*'."""
    monkeypatch.setenv("DATAPILOT_API_KEY", "")
    with TestClient(main_mod.app) as client:
        res = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert res.headers.get("access-control-allow-origin") != "*"


def test_04_rate_limiter_returns_429_with_retry_after(monkeypatch):
    """Verify sliding-window rate limiter enforces 429 + Retry-After when enabled."""
    _DEFAULT_LIMITER.reset()
    monkeypatch.setenv("DATAPILOT_DISABLE_RATE_LIMIT", "0")
    monkeypatch.setenv("DATAPILOT_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.setenv("DATAPILOT_API_KEY", "")

    with TestClient(main_mod.app) as client:
        r1 = client.post("/sql", json={"sql": "SELECT 1"})
        r2 = client.post("/sql", json={"sql": "SELECT 1"})
        r3 = client.post("/sql", json={"sql": "SELECT 1"})

    assert r1.status_code != 429
    assert r2.status_code != 429
    assert r3.status_code == 429
    assert "retry-after" in {k.lower() for k in r3.headers.keys()}
    _DEFAULT_LIMITER.reset()


def test_05_short_lived_ws_token_single_use_and_expiry(monkeypatch):
    """Verify /ws-token issues a single-use 60s token and rejects reuse or expired tokens."""
    clear_ws_tokens()
    # Unit-level expiry & single-use check
    tok = issue_ws_token(ttl_seconds=0.05)
    time.sleep(0.08)
    assert consume_ws_token(tok) is False

    tok2 = issue_ws_token(ttl_seconds=60.0)
    assert consume_ws_token(tok2) is True
    assert consume_ws_token(tok2) is False  # single-use

    # Integration check via TestClient
    monkeypatch.setenv("DATAPILOT_API_KEY", "test-secret-api-key-12345")
    with TestClient(main_mod.app) as client:
        unauth = client.post("/ws-token")
        assert unauth.status_code == 401

        auth_res = client.post("/ws-token", headers={"X-API-Key": "test-secret-api-key-12345"})
        assert auth_res.status_code == 200
        body = auth_res.json()
        assert body["ws_token"]
        assert body["expires_in"] == 60

        with client.websocket_connect(f"/ws/events?ws_token={body['ws_token']}") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "snapshot"
