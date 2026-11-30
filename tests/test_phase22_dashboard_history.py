"""Phase 22 targeted tests: Dashboard filter isolation, History histogram rendering, and Relationship error handling."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import app


def test_streamlit_dashboard_history_and_relationship_contracts():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)

    # 1. Dashboard filter isolation on table switch
    assert 'st.session_state.get("dash_active_table") != dash_table' in src
    assert 'st.session_state.dash_active_table = dash_table' in src
    assert '{k: v for k, v in raw_filters.items() if k in dash_cols}' in src

    # 2. History histogram rendering without requiring y
    assert 'c_type == "histogram" or c_y in snap_df.columns' in src

    # 3. Relationship Confirm/Reject check HTTP status before rerun
    assert "conf_resp.raise_for_status()" in src
    assert "rej_resp.raise_for_status()" in src


def test_dashboard_drilldown_and_history_histogram_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "p22.duckdb"))

    with TestClient(app) as client:
        with patch("app.services.domain_classifier.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            up1 = client.post(
                "/upload",
                files={"file": ("sales.csv", b"region,amount\nnorth,100\nsouth,200\n", "text/csv")},
            )
            assert up1.status_code == 202
            assert client.get(f"/jobs/{up1.json()['job_id']}").json()["status"] == "completed"

            up2 = client.post(
                "/upload",
                files={"file": ("employees.csv", b"department,salary\neng,500\nhr,300\n", "text/csv")},
            )
            assert up2.status_code == 202
            assert client.get(f"/jobs/{up2.json()['job_id']}").json()["status"] == "completed"

        # Same-dataset drilldown works
        dd_ok = client.post(
            "/query/drilldown",
            json={"table_name": "sales", "filters": {"region": "north"}, "metric_col": "amount"},
        )
        assert dd_ok.status_code == 200
        assert len(dd_ok.json()["results"]) == 1

        # Stale filter from sales would fail on employees (confirming why UI isolation is required)
        dd_bad = client.post(
            "/query/drilldown",
            json={"table_name": "employees", "filters": {"region": "north"}, "metric_col": "salary"},
        )
        assert dd_bad.status_code == 422

        # Histogram history record round-trips without y column
        hist_res = client.post(
            "/history",
            json={
                "table_name": "sales",
                "question": "Distribution of amount",
                "generated_sql": 'SELECT "amount" FROM "sales"',
                "result_snapshot": [{"amount": 100}, {"amount": 200}],
                "chart": {"chart_type": "histogram", "x": "amount", "y": None, "title": "Amount Distribution"},
                "answer": "Distribution computed.",
            },
        )
        assert hist_res.status_code == 201
        saved = hist_res.json()
        snap_df = pd.DataFrame(saved["result_snapshot"])
        cfg = saved["chart"]
        c_type = str(cfg.get("chart_type") or cfg.get("type") or "").lower()
        assert cfg.get("x") in snap_df.columns and (c_type == "histogram" or cfg.get("y") in snap_df.columns)
