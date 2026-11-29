"""Phase 9 tests: dataset version comparison, enterprise Prometheus metrics, /health, and API auth."""

import io
from fastapi.testclient import TestClient

from app.api.main import app


def test_dataset_version_comparison_and_key_based_diff(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "versions_test.duckdb"))

    v1_csv = (
        "order_id,revenue,notes\n"
        "ORD_1,100.0,ok\n"
        "ORD_2,200.0,ok\n"
        "ORD_3,300.0,ok\n"
    )
    # v2 removes ORD_2, modifies ORD_3 revenue, adds ORD_4, removes 'notes', adds 'discount'
    v2_csv = (
        "order_id,revenue,discount\n"
        "ORD_1,100.0,0.0\n"
        "ORD_3,450.0,10.0\n"
        "ORD_4,500.0,5.0\n"
    )

    with TestClient(app) as client:
        client.post("/reset")

        # Upload v1
        up1 = client.post(
            "/upload",
            data={"table_name": "orders_ver"},
            files={"file": ("orders_v1.csv", io.BytesIO(v1_csv.encode()), "text/csv")},
        )
        assert up1.status_code == 202
        j1 = up1.json()
        assert client.get(j1["status_url"]).json()["status"] == "completed"

        # Upload v2 to same table_name
        up2 = client.post(
            "/upload",
            data={"table_name": "orders_ver"},
            files={"file": ("orders_v2.csv", io.BytesIO(v2_csv.encode()), "text/csv")},
        )
        assert up2.status_code == 202
        j2 = up2.json()
        assert client.get(j2["status_url"]).json()["status"] == "completed"

        # List versions
        vers = client.get("/datasets/orders_ver/versions").json()
        assert len(vers) == 2
        assert [v["version"] for v in vers] == [2, 1]

        # Compare v1 vs v2
        comp_res = client.get("/datasets/orders_ver/compare")
        assert comp_res.status_code == 200
        comp = comp_res.json()
        assert comp["from_version"] == 1
        assert comp["to_version"] == 2
        assert comp["added_columns"] == ["discount"]
        assert comp["removed_columns"] == ["notes"]

        rec_cmp = comp["record_comparison"]
        assert rec_cmp["status"] == "completed"
        assert rec_cmp["key_column"] == "order_id"
        assert rec_cmp["added_records"] == 1  # ORD_4
        assert rec_cmp["removed_records"] == 1  # ORD_2
        assert rec_cmp["modified_records"] == 1  # ORD_3
        assert rec_cmp["unchanged_records"] == 1  # ORD_1

        rev_kpi = next(k for k in comp["kpi_comparisons"] if k["column"] == "revenue")
        assert rev_kpi["to_mean"] > rev_kpi["from_mean"]

        # Historical comparison reports persisted
        hist = client.get("/datasets/orders_ver/comparisons").json()
        assert len(hist) == 1
        assert hist[0]["comparison_id"] == comp["comparison_id"]
        client.post("/reset")


def test_enterprise_metrics_health_and_api_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "sec_mon.duckdb"))
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret-key")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret-key")

    with TestClient(app) as client:
        # Health & metrics remain accessible for probes
        h_res = client.get("/health")
        assert h_res.status_code == 200
        h_json = h_res.json()
        assert h_json["status"] == "healthy"
        assert h_json["checks"]["duckdb"] == "ok"

        # Unauthenticated /query rejected with 401
        unauth = client.post("/query", json={"question": "What is this dataset about?"})
        assert unauth.status_code == 401

        # User key cannot call admin /reset -> 403
        forbidden = client.post("/reset", headers={"X-API-Key": "user-secret-key"})
        assert forbidden.status_code == 403

        # Admin key succeeds on /reset
        ok_reset = client.post("/reset", headers={"Authorization": "Bearer admin-secret-key"})
        assert ok_reset.status_code == 200

        # Prometheus metrics expose new enterprise counters/gauges
        m_res = client.get("/metrics")
        assert m_res.status_code == 200
        body = m_res.text
        assert "datapilot_api_requests_total" in body
        assert "datapilot_api_errors_total" in body
        assert "datapilot_system_health" in body
        assert "datapilot_ai_response_seconds" in body
        assert "datapilot_upload_processing_seconds" in body
