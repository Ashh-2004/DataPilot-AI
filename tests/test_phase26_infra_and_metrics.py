"""Phase 6 Batch 3 tests for Docker Compose reliability and Prometheus metrics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import requests
import yaml
from fastapi.testclient import TestClient

from app.api.main import SQL_EXECUTION_LATENCY, WORKFLOW_FAILURE_COUNT, app
from app.mcp.duckdb_tool import DuckDBTool
from app.ml.alert_router import AlertRouter
from app.services.automation import AutomationService


def _load_compose() -> dict:
    compose_path = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    return yaml.safe_load(compose_path.read_text(encoding="utf-8"))


def test_compose_restart_policies_healthchecks_and_dependencies() -> None:
    compose = _load_compose()
    services = compose["services"]

    expected_services = {
        "api",
        "frontend",
        "neo4j",
        "redis",
        "ollama",
        "n8n",
        "prometheus",
        "grafana",
    }
    assert set(services.keys()) == expected_services

    for name in expected_services:
        assert services[name].get("restart") == "unless-stopped", f"{name} missing restart policy"

    assert "healthcheck" in services["redis"]
    assert "redis-cli" in " ".join(services["redis"]["healthcheck"]["test"])

    assert "healthcheck" in services["frontend"]
    assert "http://127.0.0.1:80/" in " ".join(services["frontend"]["healthcheck"]["test"])

    api_deps = services["api"]["depends_on"]
    assert api_deps["neo4j"]["condition"] == "service_healthy"
    assert api_deps["redis"]["condition"] == "service_healthy"

    frontend_deps = services["frontend"]["depends_on"]
    assert frontend_deps["api"]["condition"] == "service_healthy"


def test_sql_execution_latency_metric_recorded_and_exposed(tmp_path: Path) -> None:
    db_path = tmp_path / "metrics_test.duckdb"
    tool = DuckDBTool(database_path=str(db_path))
    with tool._connect() as conn:
        conn.execute("CREATE TABLE items (id INTEGER)")
        conn.execute("INSERT INTO items VALUES (1), (2)")

    before = SQL_EXECUTION_LATENCY._sum.get()
    rows = tool.execute_read_only("SELECT COUNT(*) AS cnt FROM items")
    assert rows == [{"cnt": 2}]
    after = SQL_EXECUTION_LATENCY._sum.get()
    assert after > before

    client = TestClient(app)
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "datapilot_sql_execution_seconds_count" in metrics_resp.text


def test_workflow_failure_metric_incremented_on_alert_router_and_automation_failures(
    tmp_path: Path,
) -> None:
    before = WORKFLOW_FAILURE_COUNT._value.get()

    router = AlertRouter()
    router.webhook_url = "http://n8n:5678/webhook/datapilot-anomaly"
    router.max_retries = 1
    with patch("app.ml.alert_router.requests.post", side_effect=requests.RequestException("network down")):
        result = router.send_payload({"event": "test"}, notification_type="anomaly_alert")

    assert result["status"] == "failed"
    after_router = WORKFLOW_FAILURE_COUNT._value.get()
    assert after_router == before + 1

    service = AutomationService(database_path=str(tmp_path / "auto_metrics.duckdb"))
    schedule = service.create_schedule(
        {
            "table_name": "sales",
            "frequency": "daily",
        }
    )
    missing_table_duckdb = DuckDBTool(database_path=str(tmp_path / "empty_sales.duckdb"))

    exec_result = service.execute_schedule(schedule["schedule_id"], missing_table_duckdb)
    assert exec_result["status"] == "failed"
    after_auto = WORKFLOW_FAILURE_COUNT._value.get()
    assert after_auto == after_router + 1

    client = TestClient(app)
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "datapilot_workflow_failures_total" in metrics_resp.text


def test_schedule_failure_with_failing_workflow_failure_webhook_counts_once(
    tmp_path: Path,
) -> None:
    router = AlertRouter()
    router.webhook_url = "http://n8n:5678/webhook/datapilot-anomaly"
    router.max_retries = 2

    service = AutomationService(
        database_path=str(tmp_path / "auto_double_count.duckdb"),
        alert_router=router,
    )
    schedule = service.create_schedule(
        {
            "table_name": "missing_sales",
            "frequency": "daily",
        }
    )
    missing_table_duckdb = DuckDBTool(database_path=str(tmp_path / "empty_for_schedule.duckdb"))

    before = WORKFLOW_FAILURE_COUNT._value.get()
    with (
        patch("app.ml.alert_router.requests.post", side_effect=requests.RequestException("n8n down")) as mock_post,
        patch("app.ml.alert_router.time.sleep"),
    ):
        exec_result = service.execute_schedule(schedule["schedule_id"], missing_table_duckdb)

    assert mock_post.call_count == 2
    assert exec_result["status"] == "failed"
    assert exec_result["notification_status"]["status"] == "failed"
    assert exec_result["notification_status"]["notification_type"] == "workflow_failure"
    assert WORKFLOW_FAILURE_COUNT._value.get() == before + 1
