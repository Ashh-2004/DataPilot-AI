"""Phase 25 targeted tests: dedicated n8n reports webhook routing and Docker Compose service URLs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import yaml

from app.mcp.duckdb_tool import DuckDBTool
from app.ml.alert_router import AlertRouter
from app.services.automation import AutomationService


def test_docker_compose_api_sets_both_internal_n8n_urls():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    api_env = compose["services"]["api"]["environment"]
    assert api_env["N8N_WEBHOOK_URL"] == "${N8N_WEBHOOK_URL:-http://n8n:5678/webhook/datapilot-anomaly}"
    assert api_env["N8N_REPORTS_WEBHOOK_URL"] == "${N8N_REPORTS_WEBHOOK_URL:-http://n8n:5678/webhook/datapilot-reports}"


def test_scheduled_report_routes_to_reports_webhook_and_preserves_auth_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://n8n:5678/webhook/datapilot-anomaly")
    monkeypatch.setenv("N8N_REPORTS_WEBHOOK_URL", "http://n8n:5678/webhook/datapilot-reports")
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", "webhook-secret-123")

    db_path = str(tmp_path / "n8n25.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute("CREATE TABLE sales (order_date VARCHAR, revenue DOUBLE)")
        conn.execute("INSERT INTO sales VALUES ('2025-01-01', 100.0), ('2025-02-01', 200.0)")

    duck = DuckDBTool(db_path)
    router = AlertRouter()
    auto = AutomationService(db_path, alert_router=router)
    sched = auto.create_schedule({"table_name": "sales", "frequency": "daily", "value_col": "revenue", "recipient": "ops@example.com"})

    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status.return_value = None

    with patch("app.ml.alert_router.requests.post", return_value=resp_ok) as mock_post:
        run_res = auto.execute_schedule(sched["schedule_id"], duck)
        assert run_res["status"] == "completed"
        assert run_res["notification_status"]["status"] == "delivered"
        assert mock_post.call_count == 1
        called_url = mock_post.call_args.args[0]
        called_headers = mock_post.call_args.kwargs["headers"]
        called_json = mock_post.call_args.kwargs["json"]
        assert called_url == "http://n8n:5678/webhook/datapilot-reports"
        assert called_headers["X-DataPilot-Webhook-Secret"] == "webhook-secret-123"
        assert called_headers["Authorization"] == "Bearer webhook-secret-123"
        assert called_json["notification_type"] == "report_delivery"
        assert called_json["recipient"] == "ops@example.com"

        # Anomaly alerts still route to N8N_WEBHOOK_URL
        anom_res = router.send({"anomaly_count": 1, "anomaly_columns": ["revenue"], "anomaly_rows": [{"revenue": 999}]}, "test")
        assert anom_res["status"] == "delivered"
        assert mock_post.call_args.args[0] == "http://n8n:5678/webhook/datapilot-anomaly"


def test_missing_or_invalid_reports_webhook_does_not_fallback_to_anomaly_webhook(tmp_path, monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://n8n:5678/webhook/datapilot-anomaly")
    monkeypatch.delenv("N8N_REPORTS_WEBHOOK_URL", raising=False)

    db_path = str(tmp_path / "n8n25_missing.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute("CREATE TABLE sales (revenue DOUBLE)")
        conn.execute("INSERT INTO sales VALUES (100.0)")

    duck = DuckDBTool(db_path)
    auto = AutomationService(db_path, alert_router=AlertRouter())
    sched = auto.create_schedule({"table_name": "sales", "frequency": "daily", "value_col": "revenue"})

    with patch("app.ml.alert_router.requests.post") as mock_post:
        res_missing = auto.execute_schedule(sched["schedule_id"], duck)
        assert res_missing["status"] == "completed"
        assert res_missing["notification_status"]["status"] == "skipped"
        assert "N8N_REPORTS_WEBHOOK_URL" in res_missing["notification_status"]["reason"]
        mock_post.assert_not_called()

        monkeypatch.setenv("N8N_REPORTS_WEBHOOK_URL", "not-a-valid-url")
        res_invalid = auto.execute_schedule(sched["schedule_id"], duck)
        assert res_invalid["notification_status"]["status"] == "skipped"
        assert "invalid" in res_invalid["notification_status"]["reason"]
        mock_post.assert_not_called()
