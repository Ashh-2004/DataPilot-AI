"""Phase 1 Security Hardening tests: centralized API auth, admin boundaries, WebSocket auth, and Streamlit headers."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.main import app


def _load_streamlit_auth_helpers() -> dict[str, Any]:
    """Load get_api_headers and api_request from streamlit_app.py without executing top-level UI code."""
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"get_api_headers", "api_request"}
    ]
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, Any] = {
        "os": __import__("os"),
        "requests": __import__("requests"),
        "Any": Any,
        "API_URL": "http://test-api:8000",
    }
    exec(compile(module, filename="streamlit_app_helpers.py", mode="exec"), namespace)
    return namespace


def test_public_probes_accessible_without_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "auth_probes.duckdb"))
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret-key")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("GET", "/datasets", None),
        ("GET", "/relationships", None),
        ("GET", "/history", None),
        ("GET", "/events", None),
        ("GET", "/automation/monitors", None),
        ("GET", "/automation/schedules", None),
        ("GET", "/automation/investigations", None),
        ("POST", "/query", {"question": "What is this dataset about?"}),
        ("POST", "/query/drilldown", {"table_name": "orders"}),
        ("POST", "/relationships/detect", None),
        ("POST", "/ml/analyze", {"table_name": "orders", "task": "anomaly"}),
        ("POST", "/events/thresholds", {"table_name": "orders", "metric": "amount", "operator": ">", "threshold": 10.0}),
        ("POST", "/automation/monitors", {"table_name": "orders", "metric": "amount", "operator": ">", "threshold": 10.0}),
        ("DELETE", "/relationships/nonexistent-id", None),
        ("DELETE", "/history/nonexistent-id", None),
    ],
)
def test_protected_endpoints_reject_missing_and_invalid_api_key(tmp_path, monkeypatch, method, path, payload):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "auth_endpoints.duckdb"))
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret-key")

    with TestClient(app) as client:
        kwargs = {"json": payload} if payload is not None else {}
        res_missing = client.request(method, path, **kwargs)
        assert res_missing.status_code == 401

        res_invalid = client.request(method, path, headers={"X-API-Key": "wrong-key"}, **kwargs)
        assert res_invalid.status_code == 401


def test_protected_endpoints_accept_valid_api_key_and_enforce_admin_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "auth_valid.duckdb"))
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret-key")

    user_headers = {"X-API-Key": "user-secret-key"}
    admin_headers = {"Authorization": "Bearer admin-secret-key"}

    with TestClient(app) as client:
        # Protected GET endpoints succeed with valid user API key
        assert client.get("/datasets", headers=user_headers).status_code == 200
        assert client.get("/relationships", headers=user_headers).status_code == 200
        assert client.get("/history", headers=user_headers).status_code == 200
        assert client.get("/events", headers=user_headers).status_code == 200
        assert client.get("/automation/monitors", headers=user_headers).status_code == 200

        # Protected POST endpoints pass auth with valid user API key
        hist_res = client.post(
            "/history",
            headers=user_headers,
            json={"question": "test", "table_name": "t1"},
        )
        assert hist_res.status_code == 201
        analysis_id = hist_res.json()["analysis_id"]

        # Upload preview passes auth with valid user API key
        prev_res = client.post(
            "/upload/preview",
            headers=user_headers,
            files={"file": ("sample.csv", b"id,amount\n1,100\n2,200\n", "text/csv")},
        )
        assert prev_res.status_code == 200
        preview_id = prev_res.json()["preview_id"]
        assert client.post(f"/upload/reject/{preview_id}", headers=user_headers).status_code == 200

        # Destructive admin endpoints reject missing key (401) and user key (403)
        assert client.post("/reset").status_code == 401
        assert client.post("/reset", headers=user_headers).status_code == 403
        assert client.delete(f"/history/{analysis_id}", headers=user_headers).status_code == 403
        assert client.delete("/relationships/some-rel", headers=user_headers).status_code == 403

        # Invalid admin key rejected with 401 by centralized middleware
        assert client.post("/reset", headers={"X-API-Key": "bad-admin-key"}).status_code == 401

        # Valid admin key succeeds on destructive endpoints
        assert client.delete(f"/history/{analysis_id}", headers=admin_headers).status_code == 200
        assert client.delete("/relationships/some-rel", headers=admin_headers).status_code == 200
        assert client.post("/reset", headers=admin_headers).status_code == 200


def test_websocket_events_authentication(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "auth_ws.duckdb"))
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret-key")

    with TestClient(app) as client:
        # Missing token -> rejected
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/events"):
                pass

        # Invalid token -> rejected
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/events", headers={"X-API-Key": "wrong-key"}):
                pass

        # Valid token via header -> accepted and receives snapshot
        with client.websocket_connect("/ws/events", headers={"X-API-Key": "user-secret-key"}) as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"

        # Valid token via query param -> accepted
        with client.websocket_connect("/ws/events?token=user-secret-key") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"


def test_streamlit_api_auth_headers_and_request_helper(monkeypatch):
    helpers = _load_streamlit_auth_helpers()
    get_api_headers = helpers["get_api_headers"]
    api_request = helpers["api_request"]

    # When keys are unset, no auth headers are sent
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)
    assert get_api_headers() == {}
    assert get_api_headers(admin=True) == {}

    # When keys are set, user calls get DATAPILOT_API_KEY and admin calls get DATAPILOT_ADMIN_KEY
    monkeypatch.setenv("DATAPILOT_API_KEY", "st-user-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "st-admin-key")
    assert get_api_headers() == {"X-API-Key": "st-user-key"}
    assert get_api_headers(admin=True) == {"X-API-Key": "st-admin-key"}

    mock_req = MagicMock(return_value=MagicMock(status_code=200))
    monkeypatch.setattr(helpers["requests"], "request", mock_req)

    api_request("GET", "/datasets", timeout=5)
    assert mock_req.call_args.kwargs["headers"]["X-API-Key"] == "st-user-key"

    api_request("POST", "/reset", admin=True, timeout=5)
    assert mock_req.call_args.kwargs["headers"]["X-API-Key"] == "st-admin-key"
