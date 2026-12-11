"""Tests for DuckDB concurrent connection management, Isolation Forest explainability, ML intelligence, and experiment tracking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.api.main as main_mod
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool, duckdb_connection
from app.ml.anomaly_detector import AnomalyDetector
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.intelligence import (
    ExperimentTracker,
    recommend_ml_operations,
    run_classification,
    run_dbscan,
    run_pca,
    run_regression,
)
from app.services.schema_profile import build_schema_profile


@pytest.fixture
def cafe_ml_df() -> pd.DataFrame:
    """Create a realistic 60-row cafe-sales-like DataFrame with normal records, a statistical outlier, and a math-rule outlier."""
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    dates = pd.date_range("2023-01-01", periods=60, freq="4D")
    items = ["Coffee", "Tea", "Sandwich", "Cake", "Juice"]
    payments = ["Credit Card", "Cash", "Digital Wallet"]
    locations = ["In-Store", "Takeaway"]

    for i in range(58):
        qty = int(rng.integers(1, 5))
        price = float(rng.choice([2.0, 3.0, 4.0, 5.0]))
        total = round(qty * price, 2)
        rows.append({
            "transaction_id": f"TXN_{1000 + i}",
            "item": items[i % len(items)],
            "quantity": qty,
            "price_per_unit": price,
            "total_spent": total,
            "payment_method": payments[i % len(payments)],
            "location": locations[i % len(locations)],
            "transaction_date": dates[i].strftime("%Y-%m-%d"),
        })

    # Row 58: Valid statistical/operational outlier (bulk order: 25 * 5.0 = 125.0, passes math rule!)
    rows.append({
        "transaction_id": "TXN_BULK",
        "item": "Coffee",
        "quantity": 25,
        "price_per_unit": 5.0,
        "total_spent": 125.0,
        "payment_method": "Credit Card",
        "location": "In-Store",
        "transaction_date": dates[58].strftime("%Y-%m-%d"),
    })
    # Row 59: Business-rule violation (math mismatch: 2 * 3.0 != 85.0)
    rows.append({
        "transaction_id": "TXN_MISMATCH",
        "item": "Tea",
        "quantity": 2,
        "price_per_unit": 3.0,
        "total_spent": 85.0,
        "payment_method": "Cash",
        "location": "Takeaway",
        "transaction_date": dates[59].strftime("%Y-%m-%d"),
    })
    return pd.DataFrame(rows)


@pytest.fixture
def cafe_ml_duckdb(tmp_path, cafe_ml_df: pd.DataFrame) -> DuckDBTool:
    db_path = str(tmp_path / "ml_concurrent.duckdb")
    tool = DuckDBTool(db_path)
    with duckdb_connection(db_path) as conn:
        conn.register("_cafe_ml_df", cafe_ml_df)
        conn.execute('CREATE TABLE "cafe_sales" AS SELECT * FROM _cafe_ml_df')
    return tool


# ---------------------------------------------------------------------------
# A. DuckDB Concurrent Connection Management
# ---------------------------------------------------------------------------

def test_duckdb_concurrent_sql_profiling_and_ml(cafe_ml_duckdb: DuckDBTool):
    """Concurrent read-only SQL, schema profiling, and RW experiment writes must not raise config-mismatch errors."""
    db_path = cafe_ml_duckdb.database_path

    def run_sql_worker(i: int):
        res = cafe_ml_duckdb.execute_read_only('SELECT COUNT(*) AS cnt FROM "cafe_sales"')
        assert res[0]["cnt"] == 60
        assert cafe_ml_duckdb.explain_query('SELECT "location", SUM("total_spent") FROM "cafe_sales" GROUP BY "location"') is None
        return i

    def run_profile_worker(i: int):
        prof = build_schema_profile(db_path, "cafe_sales")
        assert prof["row_count"] == 60
        return i

    def run_ml_log_worker(i: int):
        rec = ExperimentTracker.log_experiment(
            db_path,
            algorithm_name="ConcurrentTest",
            table_name="cafe_sales",
            selected_features=["quantity", "price_per_unit"],
            preprocessing_operations=["StandardScaler"],
            hyperparameters={"i": i},
            train_test_methodology="test",
            evaluation_metrics={"score": 0.9},
            results={"ok": True},
        )
        assert rec["table_name"] == "cafe_sales"
        return i

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for idx in range(12):
            futures.append(pool.submit(run_sql_worker, idx))
            futures.append(pool.submit(run_profile_worker, idx))
            futures.append(pool.submit(run_ml_log_worker, idx))
        results = [f.result() for f in futures]
    assert len(results) == 36


# ---------------------------------------------------------------------------
# B. Isolation Forest Reproducibility & Explainability
# ---------------------------------------------------------------------------

def test_isolation_forest_reproducibility_and_explainability(cafe_ml_df: pd.DataFrame):
    """Isolation Forest results are reproducible and provide rich, non-erroneous-biased explanations."""
    detector = AnomalyDetector(contamination=0.05)
    r1 = detector.detect(cafe_ml_df)
    r2 = detector.detect(cafe_ml_df)

    assert r1["method"] == "isolation_forest"
    assert r1["anomaly_count"] == r2["anomaly_count"] >= 2
    assert r1["anomaly_scores"] == r2["anomaly_scores"]
    assert r1["contamination"] == 0.05
    assert r1["decision_threshold"] is not None
    assert "score_distribution" in r1 and "median" in r1["score_distribution"]

    flagged_by_id = {rec["record_id"]: rec for rec in r1["flagged_records"]}
    assert "TXN_BULK" in flagged_by_id
    assert "TXN_MISMATCH" in flagged_by_id

    for rec in r1["flagged_records"]:
        assert rec["model_decision"] == "anomaly"
        assert rec["contamination"] == 0.05
        assert set(rec["features_used"]) == {"quantity", "price_per_unit", "total_spent"}
        assert rec["original_feature_values"]
        assert rec["normal_distribution_comparison"]
        assert len(rec["feature_contributions"]) >= 1
        assert rec["possible_reason"]
        assert rec["recommended_action"]

    # TXN_BULK is mathematically valid -> NOT labelled as data_quality_error or business_rule_violation
    bulk_rec = flagged_by_id["TXN_BULK"]
    assert bulk_rec["business_rule_validation"]["passed"] is True
    assert bulk_rec["anomaly_category"] in ("potential_operational_irregularity", "statistical_anomaly")

    # TXN_MISMATCH violates total = quantity * price_per_unit -> business_rule_violation
    mismatch_rec = flagged_by_id["TXN_MISMATCH"]
    assert mismatch_rec["business_rule_validation"]["passed"] is False
    assert mismatch_rec["anomaly_category"] == "business_rule_violation"


def test_ml_handles_missing_and_inf_values(cafe_ml_df: pd.DataFrame):
    """ML algorithms handle NaN and Inf values gracefully without crashing."""
    dirty = cafe_ml_df.copy()
    dirty.loc[0, "quantity"] = np.nan
    dirty.loc[1, "total_spent"] = np.inf
    dirty.loc[2, "price_per_unit"] = np.nan

    anom = AnomalyDetector().detect(dirty)
    assert anom["has_anomaly"] is True

    dbscan_res = run_dbscan(dirty)
    assert dbscan_res["status"] == "completed"

    pca_res = run_pca(dirty)
    assert pca_res["status"] == "completed"


# ---------------------------------------------------------------------------
# C & D. ML Recommendations, Algorithms, Metrics & Experiment Tracking
# ---------------------------------------------------------------------------

def test_ml_recommendations_respect_schema_and_leakage_guards(cafe_ml_df: pd.DataFrame):
    """Recommendations gate customer segmentation/basket analysis and block derived-target leakage."""
    rec = recommend_ml_operations(cafe_ml_df, table_name="cafe_sales")
    ops = {r["operation"]: r for r in rec["recommendations"]}
    not_rec = {nr["operation"]: nr["reason"] for nr in rec["not_recommended"]}

    assert "isolation_forest" in ops
    assert "kmeans_segmentation" in ops
    assert "Transaction Segmentation" in ops["kmeans_segmentation"]["title"]
    assert "dbscan_clustering" in ops
    assert "pca" in ops
    assert "forecasting" in ops
    assert "regression" in ops
    assert "classification" in ops

    # No customer_id -> no customer segmentation; no multi-item baskets -> no market basket
    assert "customer_segmentation" in not_rec
    assert "market_basket_analysis" in not_rec

    # Regression must NOT predict total_spent using quantity & price_per_unit
    reg_res = run_regression(cafe_ml_df, target_col="total_spent")
    assert reg_res["status"] == "completed"
    assert set(reg_res["excluded_derived_features"]) == {"quantity", "price_per_unit"}
    assert "quantity" not in reg_res["features_used"]
    assert "price_per_unit" not in reg_res["features_used"]
    perf = reg_res["model_performance"]
    assert {"mae", "rmse", "r2"}.issubset(perf.keys())


def test_forecasting_baselines_and_classification_metrics(cafe_ml_df: pd.DataFrame):
    """Forecasting reports MAE, RMSE, and baseline comparisons; classification reports precision, recall, F1, and confusion matrix."""
    fc = TimeSeriesForecaster.forecast(cafe_ml_df, date_col="transaction_date", value_col="total_spent", horizon=4, granularity="monthly")
    assert fc["status"] == "completed"
    fc_perf = fc["model_performance"]
    assert "mae" in fc_perf and "rmse" in fc_perf
    assert "baseline_comparisons" in fc_perf
    assert "naive_last_value" in fc_perf["baseline_comparisons"]
    assert "moving_average_3" in fc_perf["baseline_comparisons"]

    clf = run_classification(cafe_ml_df, target_col="location")
    assert clf["status"] == "completed"
    c_perf = clf["model_performance"]
    assert {"precision", "recall", "f1", "confusion_matrix"}.issubset(c_perf.keys())


def test_ml_endpoints_and_experiment_tracking(tmp_path, cafe_ml_df: pd.DataFrame, monkeypatch):
    """POST /ml/analyze and GET /ml/experiments track experiments with dataset/model versions and algorithm metrics."""
    db_path = str(tmp_path / "ml_api.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.setenv("DATAPILOT_API_KEY", "")

    with duckdb_connection(db_path) as conn:
        conn.register("_cafe_api_df", cafe_ml_df)
        conn.execute('CREATE TABLE "cafe_sales" AS SELECT * FROM _cafe_api_df')

    with TestClient(main_mod.app) as client:
        for payload in [
            {"table_name": "cafe_sales", "task": "recommend"},
            {"table_name": "cafe_sales", "task": "anomaly"},
            {"table_name": "cafe_sales", "task": "segment"},
            {"table_name": "cafe_sales", "task": "dbscan"},
            {"table_name": "cafe_sales", "task": "pca"},
            {"table_name": "cafe_sales", "task": "regression", "target_col": "total_spent"},
            {"table_name": "cafe_sales", "task": "classification", "target_col": "location"},
            {"table_name": "cafe_sales", "task": "forecast", "date_col": "transaction_date", "value_col": "total_spent", "granularity": "monthly"},
        ]:
            res = client.post("/ml/analyze", json=payload)
            assert res.status_code == 200, f"Failed for {payload}: {res.text}"

        exp_res = client.get("/ml/experiments?table_name=cafe_sales")
        assert exp_res.status_code == 200
        experiments = exp_res.json()["experiments"]
        assert len(experiments) >= 7
        for exp in experiments:
            assert exp["algorithm_name"]
            assert exp["dataset_version"] >= 1
            assert exp["model_version"].startswith("v")
            assert exp["execution_timestamp"]
            assert exp["evaluation_metrics"] is not None


# ---------------------------------------------------------------------------
# E. Chat Explanations for Anomalies & ML Recommendations
# ---------------------------------------------------------------------------

def test_chat_anomaly_explanation_and_ml_recommendations(cafe_ml_duckdb: DuckDBTool):
    """Planner + Executor + Analyzer answer 'Explain the anomalies detected' and 'What ML operations can be performed on this dataset?'."""
    from app.agents.analyzer import AnalyzerAgent

    planner = PlannerAgent(cafe_ml_duckdb, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(cafe_ml_duckdb, MagicMock())
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    p1 = planner.run({"question": "Explain the anomalies detected"})
    assert p1["plan"]["intent"] == "anomaly_explanation"
    e1 = executor.run(p1)
    a1 = analyzer.run({**p1, **e1})
    assert e1["error"] is None
    assert "TXN_BULK" in a1["answer"]
    assert "TXN_MISMATCH" in a1["answer"]
    assert "business_rule_violation" in a1["answer"]

    p2 = planner.run({"question": "What ML operations can be performed on this dataset?"})
    assert p2["plan"]["intent"] == "ml_recommendations"
    e2 = executor.run(p2)
    a2 = analyzer.run({**p2, **e2})
    assert e2["error"] is None
    assert "Isolation Forest" in a2["answer"]
    assert "DBSCAN" in a2["answer"]
    assert "customer_segmentation" in a2["answer"]

    p3 = planner.run({"question": "Explain the ML operations that can be done"})
    assert p3["plan"]["intent"] == "ml_recommendations"
    e3 = executor.run(p3)
    a3 = analyzer.run({**p3, **e3})
    assert e3["error"] is None
    assert "Isolation Forest" in a3["answer"]

    p4 = planner.run({"question": "what is the weather today"})
    assert p4["plan"]["intent"] == "out_of_scope"
    e4 = executor.run(p4)
    a4 = analyzer.run({**p4, **e4})
    assert e4["error"] is None
    assert "uploaded dataset" in a4["answer"].lower()
