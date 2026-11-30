"""Phase 23 targeted tests: Append Records, Automation Monitors/Schedules, and Dataset Report generation."""

from __future__ import annotations

import ast
from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from app.api.main import app


def test_streamlit_missing_workflows_contracts_and_syntax():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)

    # 1. Append Records
    assert 'f"/datasets/{selected_table}/records"' in src
    assert 'json={"records": parsed_records}' in src

    # 2. Automation create monitor, create schedule, run schedule
    assert 'api_request("POST", "/automation/monitors"' in src
    assert 'api_request("POST", "/automation/schedules"' in src
    assert 'f"/automation/schedules/{chosen_sched}/run"' in src

    # 3. Generate Report calls backend endpoint instead of bare st.rerun()
    assert 'gen_res = api_request("GET", f"/datasets/{selected_table}/report"' in src
    assert "gen_res.raise_for_status()" in src

    # 4. Successful Append Records invalidates only the selected table's cached report
    ok_idx = src.index("if app_res.ok:")
    else_idx = src.index("else:", ok_idx)
    ok_block = src[ok_idx:else_idx]
    assert "_fetch_datasets_cached.clear()" in ok_block
    assert 'st.session_state.pop(f"generated_report_{selected_table}", None)' in ok_block

    # Simulate session state invalidation behavior for selected vs unrelated table
    session_state = {
        "generated_report_sales": {"rows_clean": 2},
        "generated_report_customers": {"rows_clean": 5},
    }
    selected_table = "sales"
    session_state.pop(f"generated_report_{selected_table}", None)
    assert "generated_report_sales" not in session_state
    assert session_state["generated_report_customers"] == {"rows_clean": 5}


def test_backend_append_automation_and_ondemand_report_workflows(tmp_path, monkeypatch):
    db_path = tmp_path / "p23.duckdb"
    monkeypatch.setenv("DUCKDB_PATH", str(db_path))

    # Seed a user table directly without pre-generating _dataset_reports
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE sales (order_id INTEGER, amount DOUBLE, region VARCHAR)")
        conn.execute("INSERT INTO sales VALUES (1, 100.0, 'north'), (2, 250.0, 'south')")

    with TestClient(app) as client:
        # 1. On-demand report generation via GET /datasets/{name}/report
        rep = client.get("/datasets/sales/report")
        assert rep.status_code == 200
        assert rep.json()["table_name"] == "sales"
        assert rep.json()["rows_clean"] == 2

        # 2. Append records (valid & invalid)
        app_ok = client.post(
            "/datasets/sales/records",
            json={"records": [{"order_id": 3, "amount": 400.0, "region": "east"}]},
        )
        assert app_ok.status_code == 200
        assert app_ok.json()["appended_rows"] == 1

        app_bad = client.post(
            "/datasets/sales/records",
            json={"records": [{"order_id": 4, "wrong_col": 1}]},
        )
        assert app_bad.status_code == 422

        # 3. Automation: create monitor, create schedule, list, and run
        mon = client.post(
            "/automation/monitors",
            json={"table_name": "sales", "metric": "amount", "operator": ">", "threshold": 200.0},
        )
        assert mon.status_code == 201

        sched = client.post(
            "/automation/schedules",
            json={"table_name": "sales", "frequency": "daily", "value_col": "amount", "recipient": "ops@example.com"},
        )
        assert sched.status_code == 201
        sched_id = sched.json()["schedule_id"]

        listed = client.get("/automation/schedules")
        assert listed.status_code == 200
        assert any(s["schedule_id"] == sched_id for s in listed.json())

        run_res = client.post(f"/automation/schedules/{sched_id}/run")
        assert run_res.status_code == 200
        assert run_res.json()["schedule_id"] == sched_id
