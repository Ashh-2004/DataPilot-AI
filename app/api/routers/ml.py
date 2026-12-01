"""ML intelligence endpoints (anomaly, forecasting, segmentation, churn, root cause)."""

from __future__ import annotations

import duckdb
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
    task: str  # "anomaly" | "forecast" | "segment" | "churn" | "root_cause"
    date_col: str | None = None
    value_col: str | None = None
    target_col: str | None = None
    horizon: int = 6


@router.post("/ml/analyze", dependencies=[Depends(enforce_rate_limit)])
def ml_analyze(request_data: MLAnalyzeRequest, request: Request) -> JSONResponse:
    """Run anomaly detection, forecasting, segmentation, churn prediction, or root cause analysis."""
    tool = request.app.state.datapilot.duckdb_tool
    table_cols = tool.get_table_columns_map(force_refresh=True)
    if request_data.table_name not in table_cols:
        raise HTTPException(status_code=404, detail=f"Table '{request_data.table_name}' not found.")

    with duckdb.connect(tool.database_path) as conn:
        df = conn.execute(f'SELECT * FROM "{request_data.table_name}" LIMIT 50000').fetchdf()

    task = request_data.task.lower().strip()
    if task == "anomaly":
        from app.ml.anomaly_detector import AnomalyDetector
        out = AnomalyDetector().detect(df)
    elif task == "forecast":
        from app.ml.forecaster import TimeSeriesForecaster
        if not request_data.date_col or not request_data.value_col:
            raise HTTPException(status_code=422, detail="date_col and value_col are required for forecasting.")
        out = TimeSeriesForecaster.forecast(
            df,
            date_col=request_data.date_col,
            value_col=request_data.value_col,
            horizon=request_data.horizon,
        )
    elif task == "segment":
        from app.ml.segmentation import CustomerSegmenter
        out = CustomerSegmenter.segment(df)
    elif task == "churn":
        from app.ml.churn_predictor import ChurnPredictor
        out = ChurnPredictor.predict(df, target_col=request_data.target_col)
    elif task == "root_cause":
        from app.ml.root_cause import RootCauseAnalyzer
        if not request_data.value_col:
            raise HTTPException(status_code=422, detail="value_col is required for root_cause analysis.")
        out = RootCauseAnalyzer.analyze(df, metric_col=request_data.value_col, date_col=request_data.date_col)
    else:
        raise HTTPException(status_code=422, detail=f"Unsupported ML task '{request_data.task}'.")

    return JSONResponse(content=jsonable_encoder(out, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}))
