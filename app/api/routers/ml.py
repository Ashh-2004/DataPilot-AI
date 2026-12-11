"""ML intelligence endpoints (anomaly, forecasting, segmentation, churn, root cause, DBSCAN, PCA, regression, classification, recommendations)."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.services.rate_limiter import enforce_rate_limit

router = APIRouter()


class MLAnalyzeRequest(BaseModel):
    """Request body for running ML intelligence or root cause analysis on a table."""

    table_name: str
    task: str  # "anomaly" | "forecast" | "segment" | "churn" | "root_cause" | "dbscan" | "pca" | "regression" | "classification" | "recommend"
    date_col: str | None = None
    value_col: str | None = None
    target_col: str | None = None
    horizon: int = 6
    granularity: str | None = None


@router.post("/ml/analyze", dependencies=[Depends(enforce_rate_limit)])
def ml_analyze(request_data: MLAnalyzeRequest, request: Request) -> JSONResponse:
    """Run ML intelligence, recommendations, or root cause analysis and log experiment metadata."""
    tool = request.app.state.datapilot.duckdb_tool
    table_cols = tool.get_table_columns_map(force_refresh=True)
    if request_data.table_name not in table_cols:
        raise HTTPException(status_code=404, detail=f"Table '{request_data.table_name}' not found.")

    from app.mcp.duckdb_tool import duckdb_connection
    from app.ml.intelligence import (
        ExperimentTracker,
        recommend_ml_operations,
        run_classification,
        run_dbscan,
        run_pca,
        run_regression,
    )

    with duckdb_connection(tool.database_path) as conn:
        df = conn.execute(f'SELECT * FROM "{request_data.table_name}" LIMIT 50000').fetchdf()

    task = request_data.task.lower().strip()
    experiment_record = None

    if task == "recommend":
        out = recommend_ml_operations(df, table_name=request_data.table_name)
    elif task == "anomaly":
        from app.ml.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        out = detector.detect(df)
        if out.get("method") != "skipped":
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name=f"IsolationForest ({out.get('method')})",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=["MedianImputation", "InfReplacement"],
                hyperparameters={"contamination": out.get("contamination"), "random_state": 42},
                train_test_methodology="Unsupervised full-dataset scoring",
                evaluation_metrics={
                    "flagged_count": out.get("anomaly_count"),
                    "flagged_pct": out.get("flagged_pct"),
                    "score_distribution": out.get("score_distribution"),
                    "decision_threshold": out.get("decision_threshold"),
                },
                results={"anomaly_columns": out.get("anomaly_columns", [])},
            )
    elif task == "forecast":
        from app.ml.forecaster import TimeSeriesForecaster
        if not request_data.date_col or not request_data.value_col:
            raise HTTPException(status_code=422, detail="date_col and value_col are required for forecasting.")
        out = TimeSeriesForecaster.forecast(
            df,
            date_col=request_data.date_col,
            value_col=request_data.value_col,
            horizon=request_data.horizon,
            granularity=request_data.granularity,
        )
        if out.get("status") == "completed":
            perf = out["model_performance"]
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="RidgeTrendSeasonal",
                table_name=request_data.table_name,
                selected_features=[request_data.date_col, request_data.value_col],
                preprocessing_operations=[f"PeriodAggregation({out.get('frequency')})", "CyclicMonthEncoding"],
                hyperparameters={"alpha": 1.0, "horizon": request_data.horizon},
                train_test_methodology=f"Chronological holdout ({perf['train_periods']} train / {perf['test_periods']} test periods)",
                evaluation_metrics={
                    "mae": perf["mae"],
                    "rmse": perf["rmse"],
                    "baseline_comparisons": perf.get("baseline_comparisons", {}),
                },
                results={"forecast": out["forecast"]},
            )
    elif task == "segment":
        from app.ml.segmentation import CustomerSegmenter
        out = CustomerSegmenter.segment(df)
        if out.get("status") == "completed":
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="KMeans",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=["SimpleImputer(median)", "StandardScaler"],
                hyperparameters={"n_clusters": out.get("n_clusters"), "random_state": 42},
                train_test_methodology="Unsupervised silhouette-selected k",
                evaluation_metrics={
                    "silhouette_score": out.get("silhouette_score"),
                    "cluster_sizes": out.get("cluster_sizes", {}),
                },
                results={"cluster_profiles": out.get("cluster_profiles", [])},
            )
    elif task == "dbscan":
        out = run_dbscan(df)
        if out.get("status") == "completed":
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="DBSCAN",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=out.get("preprocessing", []),
                hyperparameters=out.get("hyperparameters", {}),
                train_test_methodology="Unsupervised density clustering",
                evaluation_metrics={
                    "silhouette_score": out.get("silhouette_score"),
                    "cluster_sizes": out.get("cluster_sizes", {}),
                    "noise_count": out.get("noise_count"),
                },
                results={"n_clusters": out.get("n_clusters")},
            )
    elif task == "pca":
        out = run_pca(df)
        if out.get("status") == "completed":
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="PCA",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=out.get("preprocessing", []),
                hyperparameters={"n_components": out.get("n_components")},
                train_test_methodology="Full-dataset variance decomposition",
                evaluation_metrics={
                    "explained_variance_ratio": out.get("explained_variance_ratio"),
                    "cumulative_variance_ratio": out.get("cumulative_variance_ratio"),
                },
                results={"component_loadings": out.get("component_loadings")},
            )
    elif task == "regression":
        if not request_data.target_col:
            raise HTTPException(status_code=422, detail="target_col is required for regression.")
        out = run_regression(df, target_col=request_data.target_col)
        if out.get("status") == "completed":
            perf = out["model_performance"]
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="RidgeRegression",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=out.get("preprocessing", []),
                hyperparameters=out.get("hyperparameters", {}),
                train_test_methodology=out.get("train_test_methodology", ""),
                evaluation_metrics={"mae": perf["mae"], "rmse": perf["rmse"], "r2": perf["r2"]},
                results={"excluded_derived_features": out.get("excluded_derived_features", [])},
            )
    elif task == "classification":
        out = run_classification(df, target_col=request_data.target_col)
        if out.get("status") == "completed":
            perf = out["model_performance"]
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="LogisticRegression",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=out.get("preprocessing", []),
                hyperparameters=out.get("hyperparameters", {}),
                train_test_methodology=out.get("train_test_methodology", ""),
                evaluation_metrics={
                    "precision": perf["precision"],
                    "recall": perf["recall"],
                    "f1": perf["f1"],
                    "confusion_matrix": perf["confusion_matrix"],
                },
                results={"class_labels": out.get("class_labels", [])},
            )
    elif task == "churn":
        from app.ml.churn_predictor import ChurnPredictor
        out = ChurnPredictor.predict(df, target_col=request_data.target_col)
        if out.get("status") == "completed":
            perf = out["model_performance"]
            experiment_record = ExperimentTracker.log_experiment(
                tool.database_path,
                algorithm_name="LogisticRegression (Churn)",
                table_name=request_data.table_name,
                selected_features=out.get("features_used", []),
                preprocessing_operations=["SimpleImputer", "StandardScaler", "OneHotEncoder"],
                hyperparameters={"class_weight": "balanced"},
                train_test_methodology="75/25 stratified holdout split",
                evaluation_metrics={
                    "precision": perf["precision"],
                    "recall": perf["recall"],
                    "f1": perf["f1"],
                    "confusion_matrix": perf.get("confusion_matrix"),
                },
                results={"top_risk_factors": out.get("top_risk_factors", [])},
            )
    elif task == "root_cause":
        from app.ml.root_cause import RootCauseAnalyzer
        if not request_data.value_col:
            raise HTTPException(status_code=422, detail="value_col is required for root_cause analysis.")
        out = RootCauseAnalyzer.analyze(df, metric_col=request_data.value_col, date_col=request_data.date_col)
    else:
        raise HTTPException(status_code=422, detail=f"Unsupported ML task '{request_data.task}'.")

    if experiment_record is not None and isinstance(out, dict):
        out["experiment"] = experiment_record

    return JSONResponse(content=jsonable_encoder(out, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}))


@router.get("/ml/experiments", dependencies=[Depends(enforce_rate_limit)])
def list_ml_experiments(request: Request, table_name: str | None = None, limit: int = 50) -> JSONResponse:
    """List persisted ML experiment tracking records."""
    from app.ml.intelligence import ExperimentTracker

    tool = request.app.state.datapilot.duckdb_tool
    experiments = ExperimentTracker.list_experiments(tool.database_path, table_name=table_name, limit=limit)
    return JSONResponse(content=jsonable_encoder({"experiments": experiments}))
