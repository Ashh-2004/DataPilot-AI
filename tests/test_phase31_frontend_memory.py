"""Phase 31 targeted tests for Phase 7 Batch 2B: Frontend Memory and Rendering Efficiency."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

APP_PATH = Path("app/frontend/streamlit_app.py")


def _load_batch2b_helpers() -> tuple[dict[str, Any], str]:
    src = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = {
        "_prune_chat_messages",
        "_clear_workspace_session_state",
        "render_safe_table",
        "_build_chat_csv_export",
        "_build_chat_chart_html",
    }
    selected = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, Any] = {
        "Any": Any,
        "pd": pd,
        "MAX_CHAT_MESSAGES": 40,
        "MAX_CHAT_DATAFRAMES": 10,
        "st": SimpleNamespace(),
    }
    exec(compile(mod, filename="batch2b_helpers.py", mode="exec"), ns)
    return ns, src


def test_prune_chat_messages_bounds_dataframes_and_preserves_text_sql_context() -> None:
    ns, _ = _load_batch2b_helpers()
    prune = ns["_prune_chat_messages"]

    messages: list[dict[str, Any]] = []
    for i in range(12):
        messages.append({"role": "user", "content": f"Question {i}"})
        messages.append(
            {
                "role": "assistant",
                "content": f"Answer {i}",
                "final_sql": f"SELECT {i}",
                "key_insights": [f"Insight {i}"],
                "data_frame": pd.DataFrame({"x": [i, i + 1]}),
                "chart": {"chart_type": "bar", "x": "x", "y": "x"},
            }
        )

    pruned = prune(messages, max_messages=10, max_dataframes=3)
    assert len(pruned) == 10

    # Only the newest 3 DataFrame-bearing messages keep data_frame and chart.
    df_msgs = [m for m in pruned if m.get("data_frame") is not None]
    assert len(df_msgs) == 3
    assert [m["content"] for m in df_msgs] == ["Answer 9", "Answer 10", "Answer 11"]

    # Older retained assistant messages keep text, SQL, and insights without data_frame/chart.
    older_assistant = [m for m in pruned if m["role"] == "assistant" and m.get("data_frame") is None]
    assert len(older_assistant) >= 1
    for m in older_assistant:
        assert m["content"].startswith("Answer ")
        assert m["final_sql"].startswith("SELECT ")
        assert m["key_insights"]
        assert "chart" not in m


def test_lazy_chat_exports_use_complete_data_and_gate_serialization() -> None:
    ns, src = _load_batch2b_helpers()
    build_csv = ns["_build_chat_csv_export"]
    build_html = ns["_build_chat_chart_html"]

    # Gated behind checkbox defaulting to False (never serializes eagerly on reruns).
    assert 'if st.checkbox("📥 Export CSV / Chart HTML", value=False, key=f"show_export_{idx_msg}"):' in src

    df = pd.DataFrame({"id": list(range(600)), "val": list(range(600))})
    csv_text = build_csv(df)
    lines = [line for line in csv_text.strip().splitlines() if line]
    assert len(lines) == 601  # header + all 600 rows, not truncated

    fake_fig = SimpleNamespace(to_html=lambda full_html=True, include_plotlyjs="cdn": f"<html>{full_html}:{include_plotlyjs}</html>")
    assert build_html(fake_fig) == "<html>True:cdn</html>"


def test_render_safe_table_caps_display_without_mutating_original_dataframe() -> None:
    ns, _ = _load_batch2b_helpers()
    render_table = ns["render_safe_table"]

    captions: list[str] = []
    rendered_dfs: list[pd.DataFrame] = []
    ns["st"] = SimpleNamespace(
        caption=lambda msg: captions.append(msg),
        dataframe=lambda d, use_container_width=True: rendered_dfs.append(d),
        table=lambda d: rendered_dfs.append(d),
    )

    df = pd.DataFrame({"a": list(range(750)), "b": list(range(750))})
    original_len = len(df)
    render_table(df, max_rows=500)

    assert len(df) == original_len  # original DataFrame untouched
    assert len(rendered_dfs) == 1
    assert len(rendered_dfs[0]) == 500
    assert any("500" in c and "750" in c for c in captions)

    # Small DataFrame -> no truncation caption.
    captions.clear()
    rendered_dfs.clear()
    small_df = pd.DataFrame({"a": [1, 2, 3]})
    render_table(small_df, max_rows=500)
    assert captions == []
    assert len(rendered_dfs[0]) == 3


def test_clear_workspace_session_state_removes_workspace_keys_and_preserves_preferences() -> None:
    ns, src = _load_batch2b_helpers()
    clear_ws = ns["_clear_workspace_session_state"]

    state: dict[str, Any] = {
        "messages": [{"role": "user", "content": "hi"}],
        "last_upload": {"table": "sales"},
        "pending_preview": {"preview_id": "p1"},
        "dash_drill_filters": {"region": "North"},
        "dash_active_table": "sales",
        "sql_explorer_query": "SELECT 1",
        "sql_explorer_input": "SELECT 1",
        "sql_explorer_result": {"row_count": 1},
        "sql_explorer_error": "err",
        "sql_show_schemas": True,
        "ml_res_anom_sales": {"anomalies": []},
        "generated_report_sales": {"rows": 10},
        "report_html_sales": "<html></html>",
        "ver_cmp_res_sales": {"diff": 1},
        "history_search_input": "revenue",
        "show_export_0": True,
        # Unrelated user preferences that must be preserved:
        "activity_auto_refresh": True,
        "activity_event_filter": "anomaly_detected",
        "user_theme_pref": "light",
    }

    clear_ws(state)

    assert state["messages"] == []
    assert state["last_upload"] is None
    assert state["pending_preview"] is None
    assert state["dash_drill_filters"] == {}
    for removed in (
        "dash_active_table",
        "sql_explorer_query",
        "sql_explorer_input",
        "sql_explorer_result",
        "sql_explorer_error",
        "sql_show_schemas",
        "ml_res_anom_sales",
        "generated_report_sales",
        "report_html_sales",
        "ver_cmp_res_sales",
        "history_search_input",
        "show_export_0",
    ):
        assert removed not in state

    # Preferences preserved.
    assert state["activity_auto_refresh"] is True
    assert state["activity_event_filter"] == "anomaly_detected"
    assert state["user_theme_pref"] == "light"

    # Failed /reset must NOT clear workspace state (only called in else: after raise_for_status).
    reset_block = src.split('if st.button("🗑️ Reset Database & Clear Old Datasets"', 1)[1].split("# --- TABS:", 1)[0]
    assert "except Exception as exc:" in reset_block
    assert "_clear_workspace_session_state(st.session_state)" in reset_block.split("else:", 1)[1]
    assert "_clear_workspace_session_state" not in reset_block.split("else:", 1)[0]
