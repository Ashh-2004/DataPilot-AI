"""Phase 8 tests: KPI monitoring, autonomous investigation, n8n auth/retry/dedup, and scheduled reports."""

import io
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import app
from app.ml.alert_router import AlertRouter


def test_alert_router_auth_retry_and_deduplication(monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://n8n.local/webhook/datapilot-anomaly")
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", "super-secret-token")
    monkeypatch.setenv("N8N_MAX_RETRIES", "3")
    monkeypatch.setenv("ALERT_DEDUP_WINDOW_SECONDS", "300")

    router = AlertRouter()
    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status.return_value = None

    # 1st attempt fails, 2nd succeeds
    with patch("app.ml.alert_router.requests.post", side_effect=[ConnectionError("transient"), resp_ok]) as mock_post:
        # requests.RequestException is caught; use RequestException for retry test
        import requests
        mock_post.side_effect = [requests.RequestException("transient"), resp_ok]
        res1 = router.send_payload({"table_name": "sales", "title": "Spike"}, notification_type="critical_kpi")
        assert res1["status"] == "delivered"
        assert res1["attempts"] == 2
        sent_headers = mock_post.call_args_list[-1].kwargs["headers"]
        assert sent_headers["X-DataPilot-Webhook-Secret"] == "super-secret-token"
        assert sent_headers["Authorization"] == "Bearer super-secret-token"

        # Duplicate within window is suppressed
        res2 = router.send_payload({"table_name": "sales", "title": "Spike"}, notification_type="critical_kpi")
        assert res2["status"] == "deduplicated"
        assert mock_post.call_count == 2


def test_kpi_monitor_autonomous_investigation_and_n8n_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "auto_inv.duckdb"))
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://n8n.local/webhook/datapilot-anomaly")
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", "secret-123")

    dates = pd.date_range("2024-01-01", periods=10, freq="MS")
    df = pd.DataFrame({
        "order_date": dates.strftime("%Y-%m-%d"),
        "region": ["North" if i % 2 == 0 else "South" for i in range(10)],
        "revenue": [100.0] * 9 + [9500.0],
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status.return_value = None

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("kpi_sales.csv", buf, "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        # Configure KPI monitor rule
        mon_res = client.post(
            "/automation/monitors",
            json={
                "table_name": "kpi_sales",
                "metric": "revenue",
                "operator": ">",
                "threshold": 5000.0,
                "pct_change_threshold": 50.0,
                "date_col": "order_date",
            },
        )
        assert mon_res.status_code == 201

        with patch("app.ml.alert_router.requests.post", return_value=resp_ok) as mock_post:
            eval_res = client.post("/automation/monitors/evaluate")
            assert eval_res.status_code == 200
            eval_data = eval_res.json()
            assert eval_data["triggered"] == 1
            inv = eval_data["investigations"][0]
            assert inv["severity"] == "critical"
            assert inv["notification_status"]["status"] == "delivered"
            assert "Executive Summary" in inv["executive_summary"]
            assert mock_post.called

        invs = client.get("/automation/investigations").json()
        assert len(invs) >= 1
        client.post("/reset")


def test_scheduled_report_autonomous_execution(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "sched_reports.duckdb"))
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://n8n.local/webhook/datapilot-reports")

    dates = pd.date_range("2024-01-01", periods=8, freq="MS")
    df = pd.DataFrame({
        "order_date": dates.strftime("%Y-%m-%d"),
        "region": ["North", "South"] * 4,
        "revenue": [1000.0 + i * 200.0 for i in range(8)],
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status.return_value = None

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("sched_sales.csv", buf, "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        sched_res = client.post(
            "/automation/schedules",
            json={
                "table_name": "sched_sales",
                "frequency": "weekly",
                "date_col": "order_date",
                "value_col": "revenue",
                "recipient": "execs@company.com",
                "next_run_at": past_iso,
            },
        )
        assert sched_res.status_code == 201
        schedule_id = sched_res.json()["schedule_id"]

        # Trigger due schedules independently of user interaction
        with patch("app.ml.alert_router.requests.post", return_value=resp_ok) as mock_post:
            dp = app.state.datapilot
            runs = dp.automation.run_due_schedules(dp.duckdb_tool, publisher=dp.event_bus)
            assert len(runs) == 1
            assert runs[0]["status"] == "completed"
            assert runs[0]["notification_status"]["status"] == "delivered"
            assert "Forecast Highlight" in runs[0]["executive_summary"]
            assert mock_post.called

        # Verify persisted run history & next_run_at advanced into the future
        run_hist = client.get("/automation/schedules/runs", params={"schedule_id": schedule_id}).json()
        assert len(run_hist) == 1
        assert run_hist[0]["status"] == "completed"
        updated_sched = client.get("/automation/schedules").json()[0]
        assert updated_sched["next_run_at"] > past_iso
        client.post("/reset")
