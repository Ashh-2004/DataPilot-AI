"""Phase 6 tests: Anomaly detection, forecasting, segmentation, churn prediction, and root cause analysis."""

import io
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import app
from app.ml.anomaly_detector import AnomalyDetector
from app.ml.churn_predictor import ChurnPredictor
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.root_cause import RootCauseAnalyzer
from app.ml.segmentation import CustomerSegmenter


def test_anomaly_detector_excludes_ids_and_flags_outliers():
    df = pd.DataFrame({
        "order_id": list(range(1, 22)),
        "constant_col": [1.0] * 21,
        "revenue": [100.0 + (i % 3) * 5.0 for i in range(20)] + [9500.0],
    })
    res = AnomalyDetector().detect(df)
    assert res["has_anomaly"] is True
    assert res["anomaly_count"] >= 1
    assert res["affected_metric"] == "revenue"
    assert res["method"] in ("isolation_forest", "z_score_fallback")
    assert res["severity"] in ("medium", "high")


def test_time_series_forecaster_holdout_and_skip():
    # 12 monthly periods with clear upward trend
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    df = pd.DataFrame({
        "order_date": dates.strftime("%Y-%m-%d"),
        "revenue": [1000.0 + i * 150.0 for i in range(12)],
    })
    res = TimeSeriesForecaster.forecast(df, date_col="order_date", value_col="revenue", horizon=3)
    assert res["status"] == "completed"
    assert len(res["forecast"]) == 3
    perf = res["model_performance"]
    assert perf["train_periods"] >= 8
    assert perf["test_periods"] >= 2
    assert perf["mae"] >= 0.0
    assert perf["rmse"] >= 0.0

    # Skips cleanly on < 6 periods
    short_df = df.head(4)
    skipped = TimeSeriesForecaster.forecast(short_df, date_col="order_date", value_col="revenue")
    assert skipped["status"] == "skipped"


def test_customer_segmenter_clusters_and_silhouette():
    rng = np.random.default_rng(42)
    c1 = pd.DataFrame({"spend": rng.normal(100, 5, 15), "freq": rng.normal(2, 0.3, 15)})
    c2 = pd.DataFrame({"spend": rng.normal(900, 15, 15), "freq": rng.normal(15, 1.0, 15)})
    df = pd.concat([c1, c2], ignore_index=True)

    res = CustomerSegmenter.segment(df, feature_cols=["spend", "freq"])
    assert res["status"] == "completed"
    assert res["n_clusters"] >= 2
    assert res["silhouette_score"] > 0.5
    assert sum(p["size"] for p in res["cluster_profiles"]) == 30

    # Skips when < 10 rows
    assert CustomerSegmenter.segment(df.head(5))["status"] == "skipped"


def test_churn_predictor_leakage_safe_and_skips_without_target():
    rng = np.random.default_rng(42)
    n = 40
    tenure = np.concatenate([rng.normal(2, 1, 20), rng.normal(24, 3, 20)])
    monthly_fee = np.concatenate([rng.normal(95, 5, 20), rng.normal(45, 5, 20)])
    churned = [1] * 20 + [0] * 20
    df = pd.DataFrame({
        "customer_id": [f"C_{i}" for i in range(n)],
        "cancellation_date": ["2024-05-01" if c == 1 else None for c in churned],  # leakage column
        "tenure_months": tenure,
        "monthly_fee": monthly_fee,
        "churned": churned,
    })

    res = ChurnPredictor.predict(df)
    assert res["status"] == "completed"
    assert res["target_column"] == "churned"
    assert "customer_id" not in res["features_used"]
    assert "cancellation_date" not in res["features_used"]
    assert res["model_performance"]["accuracy"] >= 0.7
    assert len(res["top_risk_factors"]) >= 1

    # Skips cleanly when no binary target exists
    no_target = df.drop(columns=["churned", "cancellation_date"])
    assert ChurnPredictor.predict(no_target)["status"] == "skipped"


def test_root_cause_analyzer_decomposes_shift_and_avoids_causal_claims():
    df = pd.DataFrame({
        "order_date": [
            "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
            "2024-02-01", "2024-02-02", "2024-02-03", "2024-02-04",
        ],
        "region": ["North", "South", "North", "South", "North", "South", "North", "South"],
        "revenue": [100.0, 100.0, 100.0, 100.0, 500.0, 110.0, 600.0, 110.0],
        "units": [10, 10, 10, 10, 50, 11, 60, 11],
    })
    res = RootCauseAnalyzer.analyze(df, metric_col="revenue", date_col="order_date")
    assert res["status"] == "completed"
    assert res["affected_metric"] == "revenue"
    assert res["current_mean"] > res["baseline_mean"]
    assert res["top_contributors"][0]["category"] == "North"
    assert res["top_contributors"][0]["contribution_pct"] > 90.0
    assert res["related_metrics"][0]["metric"] == "units"
    assert "not" in res["explanation"].lower() and "causation" in res["explanation"].lower()


def test_ml_analyze_api_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "ml_api.duckdb"))
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    df = pd.DataFrame({
        "order_date": dates.strftime("%Y-%m-%d"),
        "region": ["North" if i % 2 == 0 else "South" for i in range(12)],
        "revenue": [1000.0 + i * 100.0 for i in range(12)],
        "units": [10 + i for i in range(12)],
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("ml_sales.csv", buf, "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        f_res = client.post(
            "/ml/analyze",
            json={"table_name": "ml_sales", "task": "forecast", "date_col": "order_date", "value_col": "revenue", "horizon": 2},
        )
        assert f_res.status_code == 200
        assert f_res.json()["status"] == "completed"

        s_res = client.post("/ml/analyze", json={"table_name": "ml_sales", "task": "segment"})
        assert s_res.status_code == 200
        assert s_res.json()["status"] == "completed"

        r_res = client.post(
            "/ml/analyze",
            json={"table_name": "ml_sales", "task": "root_cause", "date_col": "order_date", "value_col": "revenue"},
        )
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "completed"

        client.post("/reset")
