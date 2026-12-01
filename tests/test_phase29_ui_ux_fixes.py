"""Phase 29 targeted tests for Phase 7 Batch 1 critical UI/UX fixes."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

APP_PATH = Path("app/frontend/streamlit_app.py")


def _load_helpers(*names: str) -> tuple[dict[str, Any], str]:
    src = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    selected: list[ast.stmt] = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_UNSAFE_ERROR_RE" for t in n.targets
        ):
            selected.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in set(names):
            selected.append(n)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = {"Any": Any, "time": __import__("time"), "re": re}
    exec(compile(mod, filename="ui_helpers.py", mode="exec"), ns)
    return ns, src


def test_no_st_stop_on_upload_and_theme_aware_css() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert "st.stop()" not in src
    style_block = src.split("# Initialize Session State", 1)[0]
    assert "var(--background-color)" in style_block
    assert "var(--secondary-background-color)" in style_block
    assert "var(--text-color)" in style_block
    assert "#0e1117" not in style_block
    assert "#1e222d" not in style_block


def test_extract_response_error_sanitizes_sensitive_and_internal_details() -> None:
    ns, _ = _load_helpers("_extract_response_error")
    fn = ns["_extract_response_error"]

    # 1. 5xx response containing a traceback must never leak traceback or resp.text.
    resp_500 = SimpleNamespace(
        status_code=500,
        headers={"content-type": "application/json"},
        json=lambda: {"detail": 'Traceback (most recent call last): File "/app/main.py", line 42'},
        text='Traceback (most recent call last): File "/app/main.py", line 42',
    )
    out_500 = fn(resp_500)
    assert out_500 == "HTTP 500: Server error while processing the request. Please try again."
    assert "Traceback" not in out_500 and "/app/main.py" not in out_500

    # 2. Non-JSON response containing a filesystem path must never leak resp.text.
    resp_non_json = SimpleNamespace(
        status_code=400,
        headers={"content-type": "text/plain"},
        text=r"Error reading C:\Users\ashis\secret.csv",
    )
    out_non_json = fn(resp_non_json)
    assert out_non_json == "HTTP 400: Request validation failed."
    assert "Users" not in out_non_json and "secret.csv" not in out_non_json

    # 3. JSON detail containing a bearer token or API key must be suppressed.
    resp_token = SimpleNamespace(
        status_code=422,
        headers={"content-type": "application/json"},
        json=lambda: {"detail": "Invalid header Authorization: Bearer supersecret_token_123"},
        text="",
    )
    out_token = fn(resp_token)
    assert out_token == "HTTP 422: Request validation failed."
    assert "supersecret_token_123" not in out_token

    # 4. JSON detail containing SQL/internal error information must be suppressed.
    resp_sql = SimpleNamespace(
        status_code=400,
        headers={"content-type": "application/json"},
        json=lambda: {"detail": "duckdb Binder Error: SELECT * FROM hidden_table failed"},
        text="",
    )
    out_sql = fn(resp_sql)
    assert out_sql == "HTTP 400: Request validation failed."
    assert "duckdb" not in out_sql and "SELECT" not in out_sql

    # 5. Safe validation message remains useful.
    resp_safe = SimpleNamespace(
        status_code=422,
        headers={"content-type": "application/json"},
        json=lambda: {"detail": "Source and target tables must be different."},
        text="",
    )
    assert fn(resp_safe) == "HTTP 422: Source and target tables must be different."

    # 6. Generic fallback for unclassifiable / oversized content.
    resp_oversized = SimpleNamespace(
        status_code=400,
        headers={"content-type": "application/json"},
        json=lambda: {"detail": "x" * 300},
        text="",
    )
    assert fn(resp_oversized) == "HTTP 400: Request validation failed."


def test_sync_sql_explorer_state_handles_table_switch_and_programmatic_updates() -> None:
    ns, _ = _load_helpers("_sync_sql_explorer_state")
    sync = ns["_sync_sql_explorer_state"]

    state: dict[str, Any] = {}
    sync(state, ["sales"], 'SELECT * FROM "sales" LIMIT 10;')
    assert state["sql_explorer_input"] == 'SELECT * FROM "sales" LIMIT 10;'

    sync(state, ["orders", "sales"], 'SELECT * FROM "orders" LIMIT 10;')
    assert state["sql_explorer_input"] == 'SELECT * FROM "orders" LIMIT 10;'

    state["sql_explorer_input"] = "SELECT COUNT(*) FROM orders;"
    sync(state, ["customers", "orders"], 'SELECT * FROM "customers" LIMIT 10;')
    assert state["sql_explorer_input"] == "SELECT COUNT(*) FROM orders;"

    state["sql_explorer_query"] = "SELECT region, SUM(revenue) FROM orders GROUP BY 1;"
    sync(state, ["customers", "orders"], 'SELECT * FROM "customers" LIMIT 10;')
    assert state["sql_explorer_input"] == "SELECT region, SUM(revenue) FROM orders GROUP BY 1;"


def test_poll_upload_job_progress_edge_cases_and_terminal_states() -> None:
    ns, _ = _load_helpers("_safe_nonneg_int", "_poll_upload_job")
    poll = ns["_poll_upload_job"]

    progress_updates: list[tuple[float, str]] = []

    class FakeProgress:
        def progress(self, val: float, text: str = "") -> None:
            assert 0.0 <= val <= 1.0
            progress_updates.append((val, text))

    ns["st"] = SimpleNamespace(progress=lambda val, text="": FakeProgress())

    # 1. Edge-case counts: null, zero, negative, malformed -> still bounded [0.0, 0.99], then completes.
    edge_payloads = [
        {"status": "running", "completed_files": None, "total_files": None, "stage": "Queued"},
        {"status": "running", "completed_files": -3, "total_files": 0, "stage": "Parsing"},
        {"status": "processing", "completed_files": "bad", "total_files": "nan", "stage": "Cleaning"},
        {"status": "completed", "completed_files": 2, "total_files": 2, "stage": "Done"},
    ]
    idx = {"i": 0}

    def fake_api_edge(method: str, path: str, timeout: int = 10):
        if path.endswith("/result"):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"table": "sales", "rows": 50})
        payload = edge_payloads[idx["i"]]
        idx["i"] += 1
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda p=payload: p)

    ns["api_request"] = fake_api_edge
    res = poll("j_edge", total_files=2, max_polls=6, poll_interval=0.0)
    assert res == {"table": "sales", "rows": 50}
    assert all(0.0 <= v <= 0.99 for v, _ in progress_updates[:-1])
    assert progress_updates[-1] == (1.0, "Analysis completed")

    # 2. Non-dictionary JSON payload -> immediate RuntimeError.
    ns["api_request"] = lambda m, p, timeout=10: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: ["unexpected", "list"]
    )
    with pytest.raises(RuntimeError, match="malformed status payload"):
        poll("j_bad_json", total_files=1, max_polls=3, poll_interval=0.0)

    # 3. Cancelled job -> immediate RuntimeError.
    ns["api_request"] = lambda m, p, timeout=10: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"status": "cancelled", "completed_files": 0, "total_files": 1}
    )
    with pytest.raises(RuntimeError, match="was cancelled"):
        poll("j_cancel", total_files=1, max_polls=3, poll_interval=0.0)

    # 4. Unknown terminal status -> immediate RuntimeError (does not loop until timeout).
    calls_unknown = {"n": 0}

    def fake_unknown(m: str, p: str, timeout: int = 10):
        calls_unknown["n"] += 1
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "aborted"})

    ns["api_request"] = fake_unknown
    with pytest.raises(RuntimeError, match="unexpected status 'aborted'"):
        poll("j_unknown", total_files=1, max_polls=5, poll_interval=0.0)
    assert calls_unknown["n"] == 1

    # 5. Valid failed job.
    ns["api_request"] = lambda m, p, timeout=10: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"status": "failed", "error": "Corrupt CSV"}
    )
    with pytest.raises(RuntimeError, match="Corrupt CSV"):
        poll("j_fail", total_files=1, max_polls=3, poll_interval=0.0)

    # 6. Timeout.
    ns["api_request"] = lambda m, p, timeout=10: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"status": "running", "completed_files": 0, "total_files": 1}
    )
    with pytest.raises(TimeoutError, match="timed out after 2 polls"):
        poll("j_timeout", total_files=1, max_polls=2, poll_interval=0.0)


def test_report_feedback_relationship_validation_and_error_visibility() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert "report_question_submitted" in src
    assert "Source and target tables must be different." in src
    assert "Dashboard query failed ({_extract_response_error(dd_res)})" in src
    assert "Detection failed ({_extract_response_error(detect_resp)})" in src
    assert "Could not load relationships: {exc}" in src
    assert "Update check failed ({_extract_response_error(chk_res)})" in src
    assert "Could not load activity events ({_extract_response_error(res)})" in src
    assert "Failed to register rule ({_extract_response_error(r)})" in src
