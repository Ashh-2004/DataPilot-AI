"""Phase 7 tests: Real-time activity events, DuckDB change polling, KPI thresholds, and WebSocket streaming."""

import io
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import app


def test_upload_and_query_emit_persisted_events(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "events_test.duckdb"))
    csv_data = "id,revenue\n1,100\n2,110\n3,105\n4,108\n5,102\n6,104\n7,106\n8,107\n9,103\n10,9500\n"

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("stream_sales.csv", io.BytesIO(csv_data.encode()), "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        events = client.get("/events").json()
        event_types = {e["event_type"] for e in events}
        assert "dataset_uploaded" in event_types
        assert "automated_report_generated" in event_types

        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            q_res = client.post("/query", json={"question": "Show records in stream_sales"})
            assert q_res.status_code == 200
            assert q_res.json()["anomaly"] is True

        events_after = client.get("/events").json()
        types_after = {e["event_type"] for e in events_after}
        assert "analysis_completed" in types_after
        assert "anomaly_detected" in types_after


def test_websocket_receives_live_dataset_update_and_threshold_breach(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "ws_live.duckdb"))
    csv_data = "id,revenue\n1,100\n2,200\n"

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("live_orders.csv", io.BytesIO(csv_data.encode()), "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        # Register KPI threshold rule: revenue > 500
        thr_res = client.post(
            "/events/thresholds",
            json={"table_name": "live_orders", "metric": "revenue", "operator": ">", "threshold": 500.0},
        )
        assert thr_res.status_code == 201

        with client.websocket_connect("/ws/events") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "snapshot"
            assert isinstance(snapshot["events"], list)

            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong == {"type": "pong"}

            # Trigger dataset update by appending a record breaching threshold (revenue=900)
            app_res = client.post(
                "/datasets/live_orders/records",
                json={"records": [{"id": 3, "revenue": 900.0}]},
            )
            assert app_res.status_code == 200
            assert app_res.json()["appended_rows"] == 1

            received_types = set()
            for _ in range(2):
                msg = ws.receive_json()
                assert msg["type"] == "event"
                received_types.add(msg["event"]["event_type"])

            assert "new_data_ingested" in received_types
            assert "kpi_threshold_breached" in received_types

    # Verify events persist across simulated restart
    with TestClient(app) as client2:
        persisted = client2.get("/events", params={"table_name": "live_orders"}).json()
        assert any(e["event_type"] == "kpi_threshold_breached" for e in persisted)
        client2.post("/reset")
