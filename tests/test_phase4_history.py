"""Phase 4 tests: Persistent analysis history CRUD, search, auto-save on /query, and restart survival."""

import io
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import app


def test_history_crud_and_search(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "hist_crud.duckdb"))

    with TestClient(app) as client:
        # 1. Create
        create_res = client.post(
            "/history",
            json={
                "table_name": "sales_data",
                "dataset_version": 2,
                "question": "What is total revenue by region?",
                "generated_sql": 'SELECT "region", SUM("revenue") AS total FROM "sales_data" GROUP BY "region"',
                "status": "success",
                "row_count": 2,
                "columns": ["region", "total"],
                "result_snapshot": [{"region": "North", "total": 500.0}, {"region": "South", "total": 300.0}],
                "chart": {"type": "bar", "x": "region", "y": "total"},
                "answer": "North leads with 500.0.",
                "key_insights": ["North leads at 500.0"],
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        aid = created["analysis_id"]
        assert created["table_name"] == "sales_data"
        assert created["dataset_version"] == 2
        assert created["executed_at"]

        # 2. List & Get
        listed = client.get("/history").json()
        assert any(item["analysis_id"] == aid for item in listed)

        fetched = client.get(f"/history/{aid}").json()
        assert fetched["question"] == "What is total revenue by region?"
        assert fetched["result_snapshot"][0]["region"] == "North"
        assert fetched["chart"]["x"] == "region"

        # 3. Search
        search_hit = client.get("/history/search", params={"q": "revenue"}).json()
        assert any(item["analysis_id"] == aid for item in search_hit)
        search_miss = client.get("/history/search", params={"q": "nonexistent_xyz"}).json()
        assert not any(item["analysis_id"] == aid for item in search_miss)

        # 4. Delete
        del_res = client.delete(f"/history/{aid}")
        assert del_res.status_code == 200
        assert client.get(f"/history/{aid}").status_code == 404
        assert client.delete(f"/history/{aid}").status_code == 404


def test_query_auto_persists_and_survives_app_restart(tmp_path, monkeypatch):
    db_file = str(tmp_path / "restart_persist.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_file)

    csv_data = "order_id,region,total_amount\n1,East,120\n2,West,280\n3,East,80\n"
    analysis_id = None

    # Session 1: upload dataset and run a query
    with TestClient(app) as client1:
        client1.post("/reset")
        up = client1.post(
            "/upload",
            files={"file": ("regional_orders.csv", io.BytesIO(csv_data.encode()), "text/csv")},
        )
        assert up.status_code == 202
        job = up.json()
        assert client1.get(job["status_url"]).json()["status"] == "completed"

        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            q_res = client1.post(
                "/query",
                json={"question": "What is the total_amount by region in regional_orders?"},
            )
            assert q_res.status_code == 200
            q_payload = q_res.json()
            assert q_payload["error"] is None
            analysis_id = q_payload.get("analysis_id")
            assert analysis_id

    # Session 2 (simulated application restart with fresh DataPilotApp lifespan on same DuckDB)
    with TestClient(app) as client2:
        hist_list = client2.get("/history").json()
        assert any(item["analysis_id"] == analysis_id for item in hist_list)

        reopened = client2.get(f"/history/{analysis_id}")
        assert reopened.status_code == 200
        rec = reopened.json()
        assert rec["table_name"] == "regional_orders"
        assert rec["status"] == "success"
        assert rec["generated_sql"]
        assert len(rec["result_snapshot"]) == 2
        assert rec["answer"]
        assert len(rec["key_insights"]) >= 1
        assert rec["chart"] is not None

        client2.post("/reset")
