"""Query, drill-down, direct SQL, and analysis history endpoints."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.api.auth import require_admin_auth, require_api_auth
from app.services.agent_security import redact_sensitive_error
from app.services.events import ActivityEvent
from app.services.rate_limiter import enforce_rate_limit

router = APIRouter()


class QueryRequest(BaseModel):
    """Request body for natural-language queries."""

    question: str = Field(..., max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    table_name: str | None = Field(default=None, max_length=200)


class SQLQueryRequest(BaseModel):
    """Request body for direct read-only SQL execution."""

    sql: str = Field(..., max_length=10000)


class DrilldownRequest(BaseModel):
    """Request body for validated hierarchical dashboard drill-down."""

    table_name: str
    filters: dict[str, Any] = Field(default_factory=dict)
    group_by: str | None = None
    metric_col: str | None = None
    limit: int = Field(default=200, ge=1, le=10000)


class AnalysisHistoryCreate(BaseModel):
    """Payload for creating a persistent analysis history record."""

    analysis_id: str | None = None
    table_name: str = ""
    dataset_version: int | None = None
    question: str
    generated_sql: str = ""
    status: str = "success"
    error: str | None = None
    row_count: int | None = None
    columns: list[str] = Field(default_factory=list)
    result_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    answer: str = ""
    key_insights: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    sql_explanation: str | None = None


@router.post("/query", dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)])
def query(body: QueryRequest, request: Request) -> JSONResponse:
    """Run the Planner -> Executor -> Analyzer pipeline."""
    import app.api.main as main_mod

    if not body.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    main_mod.QUERY_COUNT.inc()
    q_started = time.perf_counter()
    dp = request.app.state.datapilot
    try:
        pipeline_input: dict[str, Any] = {
            "question": body.question,
            "history": body.history[-8:],
        }
        if body.table_name:
            pipeline_input["table_name"] = body.table_name
        raw_result = dp.pipeline.invoke(pipeline_input)
        main_mod.AI_RESPONSE_LATENCY.observe(time.perf_counter() - q_started)
        if raw_result.get("anomaly"):
            main_mod.ANOMALY_COUNT.inc()
        safe_result = jsonable_encoder(
            dict(raw_result),
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
        try:
            plan_tables = safe_result.get("plan", {}).get("tables", []) if isinstance(safe_result.get("plan"), dict) else []
            primary_table = plan_tables[0] if plan_tables else ""
            if len(plan_tables) > 1:
                primary_table = ",".join(plan_tables)
            saved_hist = dp.duckdb_tool.save_analysis_history({
                "table_name": primary_table,
                "question": body.question,
                "generated_sql": safe_result.get("final_sql") or "",
                "status": "failed" if safe_result.get("error") else "success",
                "error": safe_result.get("error"),
                "row_count": len(safe_result.get("results") or []),
                "columns": safe_result.get("columns") or [],
                "result_snapshot": (safe_result.get("results") or [])[:200],
                "chart": safe_result.get("chart"),
                "answer": safe_result.get("answer") or "",
                "key_insights": safe_result.get("key_insights") or [],
                "recommendations": safe_result.get("recommendations") or [],
                "limitations": safe_result.get("limitations") or [],
                "sql_explanation": safe_result.get("sql_explanation"),
            })
            safe_result["analysis_id"] = saved_hist.get("analysis_id")
        except Exception as hist_exc:
            main_mod.LOGGER.warning("Could not persist analysis history: %s", hist_exc)

        try:
            bus = dp.event_bus
            plan_tables = safe_result.get("plan", {}).get("tables", []) if isinstance(safe_result.get("plan"), dict) else []
            tbl_label = ", ".join(plan_tables) if plan_tables else None
            bus.publish(ActivityEvent(
                event_type="analysis_completed",
                title="Analysis completed",
                message=f"Question answered ({len(safe_result.get('results') or [])} rows): {body.question}",
                table_name=tbl_label,
                severity="info",
                metadata={"analysis_id": safe_result.get("analysis_id"), "rows": len(safe_result.get("results") or [])},
            ))
            if safe_result.get("anomaly"):
                anom_det = safe_result.get("anomaly_details") or {}
                bus.publish(ActivityEvent(
                    event_type="anomaly_detected",
                    title="Anomaly detected in query results",
                    message=f"Flagged {anom_det.get('anomaly_count', 0)} anomalous row(s) on {anom_det.get('affected_metric', 'metric')}.",
                    table_name=tbl_label,
                    severity=str(anom_det.get("severity", "warning")),
                    metadata={"anomaly_count": anom_det.get("anomaly_count", 0), "affected_metric": anom_det.get("affected_metric")},
                ))
        except Exception as ev_exc:
            main_mod.LOGGER.debug("Event emission failed on /query: %s", ev_exc)

        return JSONResponse(content=safe_result)
    except Exception as exc:
        main_mod.ERROR_COUNT.inc()
        main_mod.LOGGER.exception("Pipeline invocation failed for question '%s': %s", body.question, exc)
        raise HTTPException(status_code=500, detail=redact_sensitive_error(str(exc))) from exc


@router.post("/query/drilldown")
def query_drilldown(body: DrilldownRequest, request: Request) -> JSONResponse:
    """Execute a validated read-only drill-down query and return updated chart and KPI cards."""
    from app.services.dashboard import (
        build_drilldown_sql,
        compute_kpi_cards,
        detect_hierarchy,
        recommend_chart_spec,
    )

    tool = request.app.state.datapilot.duckdb_tool
    table_cols_map = tool.get_table_columns_map(force_refresh=True)
    if body.table_name not in table_cols_map:
        raise HTTPException(status_code=404, detail=f"Table '{body.table_name}' not found.")

    cols = table_cols_map[body.table_name]
    try:
        sql = build_drilldown_sql(
            table_name=body.table_name,
            table_columns=cols,
            filters=body.filters,
            group_by=body.group_by,
            metric_col=body.metric_col,
            limit=body.limit,
        )
        results = tool.execute_read_only(sql)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=redact_sensitive_error(str(exc))) from exc

    df = pd.DataFrame(results)
    result_cols = list(results[0].keys()) if results else []
    chart = recommend_chart_spec(results, result_cols)
    kpi_cards = compute_kpi_cards(df)
    hierarchy = detect_hierarchy(cols)

    return JSONResponse(
        content=jsonable_encoder(
            {
                "table_name": body.table_name,
                "sql": sql,
                "columns": result_cols,
                "results": results,
                "row_count": len(results),
                "chart": chart,
                "kpi_cards": kpi_cards,
                "hierarchy": hierarchy,
            },
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@router.post("/sql", dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)])
def execute_sql_endpoint(body: SQLQueryRequest, request: Request) -> JSONResponse:
    """Execute a validated read-only SQL query against DuckDB."""
    import app.api.main as main_mod
    from app.services.sql_guardrails import SQLValidationError, validate_sql

    raw_sql = body.sql.strip()
    if not raw_sql:
        raise HTTPException(status_code=422, detail="SQL query must not be empty.")

    tool = request.app.state.datapilot.duckdb_tool
    table_cols = tool.get_table_columns_map(force_refresh=True)
    if not table_cols:
        raise HTTPException(status_code=400, detail="No datasets are loaded in DuckDB.")

    started = time.perf_counter()
    try:
        validated_sql = validate_sql(raw_sql, table_columns=table_cols)
        results = tool.execute_read_only(validated_sql)
    except SQLValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        main_mod.LOGGER.warning("SQL execution failed: %s", exc)
        raise HTTPException(status_code=422, detail=f"SQL execution failed: {redact_sensitive_error(str(exc))}") from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    cols = list(results[0].keys()) if results else []
    return JSONResponse(
        content=jsonable_encoder(
            {
                "sql": validated_sql,
                "columns": cols,
                "results": results,
                "row_count": len(results),
                "elapsed_ms": elapsed_ms,
            },
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@router.post("/history", status_code=201)
def create_analysis_history(record: AnalysisHistoryCreate, request: Request) -> JSONResponse:
    """Create a persistent analysis history record."""
    payload = record.model_dump() if hasattr(record, "model_dump") else record.dict()
    saved = request.app.state.datapilot.duckdb_tool.save_analysis_history(payload)
    return JSONResponse(
        status_code=201,
        content=jsonable_encoder(saved, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}),
    )


@router.get("/history")
def list_analysis_history(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    table_name: str | None = None,
    q: str | None = None,
) -> JSONResponse:
    """List persisted analysis history records."""
    items = request.app.state.datapilot.duckdb_tool.list_analysis_history(
        limit=limit, offset=offset, table_name=table_name, search=q
    )
    return JSONResponse(
        content=jsonable_encoder(items, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@router.get("/history/search")
def search_analysis_history(
    request: Request,
    q: str = "",
    table_name: str | None = None,
    limit: int = 50,
) -> JSONResponse:
    """Search persisted analysis history by question, SQL, answer, or table name."""
    items = request.app.state.datapilot.duckdb_tool.list_analysis_history(
        limit=limit, offset=0, table_name=table_name, search=q
    )
    return JSONResponse(
        content=jsonable_encoder(items, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@router.get("/history/{analysis_id}")
def get_analysis_history_item(analysis_id: str, request: Request) -> JSONResponse:
    """Retrieve a single analysis history record by ID."""
    item = request.app.state.datapilot.duckdb_tool.get_analysis_history(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' was not found.")
    return JSONResponse(
        content=jsonable_encoder(item, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@router.delete("/history/{analysis_id}", dependencies=[Depends(require_admin_auth)])
def delete_analysis_history_item(analysis_id: str, request: Request) -> dict[str, str]:
    """Delete an analysis history record by ID."""
    deleted = request.app.state.datapilot.duckdb_tool.delete_analysis_history(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' was not found.")
    return {"message": f"Analysis '{analysis_id}' deleted."}
