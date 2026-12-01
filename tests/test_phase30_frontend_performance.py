"""Phase 30 targeted tests for Phase 7 Batch 2A: Frontend Caching, Lazy Loading and Poller Control."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

APP_PATH = Path("app/frontend/streamlit_app.py")


def _make_cache_data_shim():
    """Minimal functional @st.cache_data shim with real key isolation and .clear()."""
    def cache_data(ttl: int = 10, show_spinner: bool = False):
        def decorator(fn):
            store: dict[tuple[Any, ...], Any] = {}

            def wrapper(*args, **kwargs):
                key = (args, tuple(sorted(kwargs.items())))
                if key in store:
                    return store[key]
                res = fn(*args, **kwargs)
                store[key] = res
                return res

            def clear():
                store.clear()

            wrapper.clear = clear
            wrapper._store = store
            wrapper._ttl = ttl
            return wrapper

        return decorator

    return cache_data


def _load_cache_helpers() -> tuple[dict[str, Any], str]:
    src = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted_funcs = {
        "_extract_response_error",
        "get_api_headers",
        "_auth_cache_key",
        "_fetch_datasets_cached",
        "get_datasets_list",
        "_fetch_dataset_report_cached",
        "_fetch_dataset_versions_cached",
        "_fetch_dataset_comparisons_cached",
        "_fetch_relationships_cached",
        "_fetch_history_cached",
        "_fetch_automation_cached",
        "_invalidate_frontend_caches",
    }
    selected: list[ast.stmt] = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_UNSAFE_ERROR_RE" for t in n.targets
        ):
            selected.append(n)
        elif isinstance(n, ast.ClassDef) and n.name == "_UncachedHttpError":
            selected.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in wanted_funcs:
            selected.append(n)

    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = {
        "Any": Any,
        "os": __import__("os"),
        "re": re,
        "API_URL": "http://api:8000",
        "st": SimpleNamespace(cache_data=_make_cache_data_shim()),
        "requests": SimpleNamespace(),
    }
    exec(compile(mod, filename="cache_helpers.py", mode="exec"), ns)
    return ns, src


def test_cache_hit_miss_and_key_isolation_across_api_keys_and_tables() -> None:
    ns, _ = _load_cache_helpers()
    calls: list[tuple[str, str]] = []

    def fake_get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None, timeout: int = 10):
        key_hdr = (headers or {}).get("X-API-Key", "")
        calls.append((url, key_hdr))
        return SimpleNamespace(
            ok=True,
            status_code=200,
            json=lambda: {"url": url, "key": key_hdr},
        )

    ns["requests"] = SimpleNamespace(get=fake_get)
    fetch_rep = ns["_fetch_dataset_report_cached"]
    assert fetch_rep._ttl == 10

    # First call -> cache miss.
    r1 = fetch_rep("http://api:8000", "key-a", "sales")
    assert r1 == {"url": "http://api:8000/datasets/sales/report", "key": "key-a"}
    assert len(calls) == 1

    # Same URL, key, table -> cache hit (no new HTTP call).
    r2 = fetch_rep("http://api:8000", "key-a", "sales")
    assert r2 == r1
    assert len(calls) == 1

    # Different table -> cache miss.
    r3 = fetch_rep("http://api:8000", "key-a", "orders")
    assert r3["url"].endswith("/orders/report")
    assert len(calls) == 2

    # Different API key -> isolated cache entry, must NOT share key-a's cached data.
    r4 = fetch_rep("http://api:8000", "key-b", "sales")
    assert r4["key"] == "key-b"
    assert len(calls) == 3


def test_unsuccessful_http_responses_are_never_cached() -> None:
    ns, _ = _load_cache_helpers()
    Err = ns["_UncachedHttpError"]
    attempts = {"n": 0}

    def fake_get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None, timeout: int = 10):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return SimpleNamespace(ok=False, status_code=503, headers={}, text="unavailable")
        return SimpleNamespace(ok=True, status_code=200, json=lambda: [{"rel_id": "r1"}])

    ns["requests"] = SimpleNamespace(get=fake_get)
    fetch_rels = ns["_fetch_relationships_cached"]

    with pytest.raises(Err, match="HTTP 503"):
        fetch_rels("http://api:8000", "key-a")

    # Second call must retry because the 503 error was not cached.
    res = fetch_rels("http://api:8000", "key-a")
    assert res == [{"rel_id": "r1"}]
    assert attempts["n"] == 2


def test_targeted_and_full_cache_invalidation() -> None:
    ns, _ = _load_cache_helpers()
    calls: list[str] = []

    def fake_get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None, timeout: int = 10):
        calls.append(url)
        return SimpleNamespace(ok=True, status_code=200, json=lambda: [{"ok": True}])

    ns["requests"] = SimpleNamespace(get=fake_get)
    invalidate = ns["_invalidate_frontend_caches"]

    ns["_fetch_dataset_report_cached"]("http://api:8000", "", "sales")
    ns["_fetch_relationships_cached"]("http://api:8000", "")
    ns["_fetch_history_cached"]("http://api:8000", "", "/history", "", 50)
    ns["_fetch_automation_cached"]("http://api:8000", "", "/automation/monitors", None)
    assert len(calls) == 4

    # Targeted invalidation of relationships only clears relationships, not datasets/history/automation.
    invalidate("relationships")
    ns["_fetch_dataset_report_cached"]("http://api:8000", "", "sales")
    ns["_fetch_history_cached"]("http://api:8000", "", "/history", "", 50)
    ns["_fetch_automation_cached"]("http://api:8000", "", "/automation/monitors", None)
    assert len(calls) == 4  # all 3 still cached!
    ns["_fetch_relationships_cached"]("http://api:8000", "")
    assert len(calls) == 5  # relationships refetched

    # Full invalidation clears all scopes.
    invalidate("all")
    ns["_fetch_dataset_report_cached"]("http://api:8000", "", "sales")
    ns["_fetch_history_cached"]("http://api:8000", "", "/history", "", 50)
    ns["_fetch_automation_cached"]("http://api:8000", "", "/automation/monitors", None)
    assert len(calls) == 8


def test_sql_schemas_report_html_and_poller_are_lazy_and_opt_in() -> None:
    src = APP_PATH.read_text(encoding="utf-8")

    # SQL Explorer gates schema fetching behind sql_show_schemas (default False).
    assert 'show_schemas = st.checkbox("Load table & column schemas", value=False, key="sql_show_schemas")' in src
    assert "if show_schemas:" in src

    # Report HTML is only fetched when user clicks Prepare HTML Report, and cleared on regeneration/append.
    assert 'if st.button("📄 Prepare HTML Report", key=f"prep_html_btn_{selected_table}"' in src
    assert 'st.session_state.pop(f"report_html_{selected_table}", None)' in src

    # Activity poller defaults OFF and only invokes @st.fragment(run_every=5) when auto_refresh_events is True.
    assert 'auto_refresh_events = st.checkbox(\n            "🔄 Auto-refresh (5s)",\n            value=False,\n            key="activity_auto_refresh",' in src
    assert 'key="activity_manual_refresh_btn"' in src
    assert "if auto_refresh_events:\n        _poll_activity_fragment(ev_filter)\n    else:\n        _render_activity_events_body(ev_filter)" in src
    assert "run_every=5" in src
    assert "st.session_state" not in src.split("@st.fragment(run_every=5)", 1)[1].split("def _poll_activity_fragment", 1)[0]


def test_history_and_automation_cache_key_isolation() -> None:
    ns, _ = _load_cache_helpers()
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def fake_get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None, timeout: int = 10):
        calls.append((url, params))
        return SimpleNamespace(ok=True, status_code=200, json=lambda: [{"url": url, "params": params}])

    ns["requests"] = SimpleNamespace(get=fake_get)
    fetch_hist = ns["_fetch_history_cached"]
    fetch_auto = ns["_fetch_automation_cached"]

    # _fetch_history_cached isolates endpoint, query, and limit.
    h1 = fetch_hist("http://api:8000", "k1", "/history", "", 50)
    h1_hit = fetch_hist("http://api:8000", "k1", "/history", "", 50)
    assert h1 == h1_hit
    assert len(calls) == 1

    fetch_hist("http://api:8000", "k1", "/history/search", "revenue", 50)
    fetch_hist("http://api:8000", "k1", "/history/search", "margin", 50)
    fetch_hist("http://api:8000", "k1", "/history/search", "margin", 10)
    assert len(calls) == 4

    # _fetch_automation_cached isolates path and limit.
    fetch_auto("http://api:8000", "k1", "/automation/monitors", None)
    fetch_auto("http://api:8000", "k1", "/automation/monitors", None)  # hit
    fetch_auto("http://api:8000", "k1", "/automation/investigations", 10)
    fetch_auto("http://api:8000", "k1", "/automation/investigations", 25)
    assert len(calls) == 7


def test_failed_mutation_preserves_cache_while_successful_mutation_invalidates() -> None:
    ns, _ = _load_cache_helpers()
    calls: list[str] = []

    def fake_get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None, timeout: int = 10):
        calls.append(url)
        return SimpleNamespace(ok=True, status_code=200, json=lambda: [{"id": len(calls)}])

    ns["requests"] = SimpleNamespace(get=fake_get)
    fetch_hist = ns["_fetch_history_cached"]
    invalidate = ns["_invalidate_frontend_caches"]

    # Populate cache.
    initial = fetch_hist("http://api:8000", "k1", "/history", "", 50)
    assert len(calls) == 1

    # Simulate failed mutation (does not call invalidate).
    def run_mutation(ok: bool) -> None:
        if not ok:
            raise RuntimeError("backend error")
        invalidate("history")

    with pytest.raises(RuntimeError):
        run_mutation(False)

    # Cached value remains available without refetching.
    assert fetch_hist("http://api:8000", "k1", "/history", "", 50) == initial
    assert len(calls) == 1

    # Successful mutation invalidates the cache.
    run_mutation(True)
    refreshed = fetch_hist("http://api:8000", "k1", "/history", "", 50)
    assert refreshed != initial
    assert len(calls) == 2
