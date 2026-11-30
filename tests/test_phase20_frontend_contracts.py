"""Phase 20 targeted tests: P0 Streamlit-to-backend integration contracts (ML & Upload/Sidebar)."""

from __future__ import annotations

import ast
import io
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import app


def test_streamlit_p0_contracts_and_syntax():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)

    # Sidebar uploader & health check contracts
    assert 'type=["csv", "xlsx", "json", "parquet"]' in src
    assert '"xls"' not in src
    assert 'api_request("GET", "/health"' in src
    assert 'api_request("GET", "/metrics"' not in src
    assert 'prev.get("raw_sample")' in src
    assert 'prev.get("clean_sample")' in src
    assert 'upload_form_data["sheet_name"]' in src
    assert 'upload_form_data["table_name"]' in src

    # ML Intelligence contracts
    assert 'anom_res.get("anomaly_rows")' in src
    assert 'anom_res.get("anomaly_columns")' in src
    assert 'anom_res.get("anomalies")' not in src

    assert '("forecast", "lower_95", "upper_95")' in src
    assert '"predicted"' not in src

    assert '"segment_id" in prof_df.columns' in src
    assert '"cluster" in prof_df.columns' not in src

    assert 'churn_res.get("model_performance", {})' in src
    assert 'churn_res.get("top_risk_factors", [])' in src
    assert 'feature_importances' not in src

    assert 'rca_res.get("explanation"' in src
    assert 'rca_res.get("top_contributors"' in src
    assert 'rca_res.get("related_metrics"' in src
    assert 'top_drivers' not in src


def test_backend_health_upload_options_and_ml_contracts(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "p20.duckdb"))

    # Build a multi-sheet Excel workbook with 25 rows for ML coverage
    df = pd.DataFrame({
        "dt": pd.date_range("2025-01-01", periods=25, freq="W").strftime("%Y-%m-%d"),
        "region": ["north", "south", "east", "west", "north"] * 5,
        "revenue": [100.0 + i * 10.0 + (500.0 if i == 24 else 0.0) for i in range(25)],
        "tenure": [float(i + 1) for i in range(25)],
        "churn": [0, 1, 0, 1, 0] * 5,
    })
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="MetricsSheet", index=False)
    xlsx_bytes = buf.getvalue()

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"

        # Preview with sheet_name returns raw_sample and clean_sample
        prev = client.post(
            "/upload/preview",
            files={"file": ("metrics.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            data={"sheet_name": "MetricsSheet"},
        )
        assert prev.status_code == 200
        prev_json = prev.json()
        assert len(prev_json["raw_sample"]) == 5
        assert len(prev_json["clean_sample"]) == 5
        client.post(f"/upload/reject/{prev_json['preview_id']}")

        # Upload with custom sheet_name and table_name
        with patch("app.services.domain_classifier.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            up = client.post(
                "/upload",
                files={"file": ("metrics.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
                data={"sheet_name": "MetricsSheet", "table_name": "custom_metrics"},
            )
        assert up.status_code == 202
        job_id = up.json()["job_id"]
        assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"

        # Verify all 5 ML responses match updated frontend keys
        anom = client.post("/ml/analyze", json={"table_name": "custom_metrics", "task": "anomaly"}).json()
        assert "anomaly_rows" in anom and "anomaly_columns" in anom

        fc = client.post("/ml/analyze", json={"table_name": "custom_metrics", "task": "forecast", "date_col": "dt", "value_col": "revenue", "horizon": 3}).json()
        assert fc["status"] == "completed"
        assert {"period", "forecast", "lower_95", "upper_95"}.issubset(fc["forecast"][0].keys())

        seg = client.post("/ml/analyze", json={"table_name": "custom_metrics", "task": "segment"}).json()
        assert seg["status"] == "completed"
        assert "segment_id" in seg["cluster_profiles"][0]

        ch = client.post("/ml/analyze", json={"table_name": "custom_metrics", "task": "churn", "target_col": "churn"}).json()
        assert ch["status"] == "completed"
        assert "model_performance" in ch and "top_risk_factors" in ch

        rca = client.post("/ml/analyze", json={"table_name": "custom_metrics", "task": "root_cause", "value_col": "revenue", "date_col": "dt"}).json()
        assert rca["status"] == "completed"
        assert "explanation" in rca and "top_contributors" in rca and "related_metrics" in rca
