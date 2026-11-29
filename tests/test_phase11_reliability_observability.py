"""Phase 2 Reliability & Observability tests: REDIS_URL in PlannerAgent, bounded Prometheus labels, and record append schema validation."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agents.planner import PlannerAgent
from app.api.main import app


def test_planner_get_redis_client_uses_redis_url(monkeypatch):
    import redis as redis_lib
    import app.agents.planner as planner_mod

    monkeypatch.setattr(planner_mod, "_REDIS_AVAILABLE", None)
    monkeypatch.setattr(planner_mod, "_REDIS_LAST_CHECK", 0.0)
    monkeypatch.setenv("REDIS_URL", "redis://redis-service:6379/2")

    mock_client = MagicMock()
    mock_from_url = MagicMock(return_value=mock_client)
    monkeypatch.setattr(redis_lib.Redis, "from_url", mock_from_url)

    client = PlannerAgent._get_redis_client()
    assert client is mock_client
    mock_from_url.assert_called_once()
    assert mock_from_url.call_args.args[0] == "redis://redis-service:6379/2"
    mock_client.ping.assert_called_once()


def test_prometheus_endpoint_label_is_bounded_route_template(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "prom_labels.duckdb"))
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    with TestClient(app) as client:
        client.get("/datasets/unique_table_abc_999/report")
        client.get("/nonexistent/random_path_xyz_123")
        metrics_text = client.get("/metrics").text

    assert 'endpoint="/datasets/{name}/report"' in metrics_text
    assert 'endpoint="/__unmatched__"' in metrics_text
    assert "unique_table_abc_999" not in metrics_text
    assert "random_path_xyz_123" not in metrics_text


def test_append_dataset_records_validates_schema_and_column_order(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "append_schema.duckdb"))
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_data = "order_id,amount\n1,10.5\n2,20.0\n"
    with TestClient(app) as client:
        up = client.post(
            "/upload",
            data={"table_name": "sales_append"},
            files={"file": ("sales_append.csv", io.BytesIO(csv_data.encode()), "text/csv")},
        )
        assert up.status_code == 202
        job_id = up.json()["job_id"]
        assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"

        # Unknown column -> 422
        bad_unknown = client.post(
            "/datasets/sales_append/records",
            json={"records": [{"order_id": 3, "amount": 30.0, "extra_col": "x"}]},
        )
        assert bad_unknown.status_code == 422
        assert "Unknown column" in bad_unknown.json()["detail"]

        # Missing column -> 422
        bad_missing = client.post(
            "/datasets/sales_append/records",
            json={"records": [{"order_id": 3}]},
        )
        assert bad_missing.status_code == 422
        assert "Missing required column" in bad_missing.json()["detail"]

        # Reordered valid columns -> 200
        ok_res = client.post(
            "/datasets/sales_append/records",
            json={"records": [{"amount": 30.0, "order_id": 3}]},
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["appended_rows"] == 1
