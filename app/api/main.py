"""FastAPI entrypoint exposing uploads, queries, metrics, and pipeline wiring."""

import asyncio
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

import duckdb
import openpyxl
import pandas as pd
import pyarrow
import requests
import tempfile
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from langgraph.graph import END, START, StateGraph
from neo4j.exceptions import Neo4jError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.agents.state import PipelineState
from app.mcp.duckdb_tool import DuckDBTool
from app.mcp.neo4j_tool import Neo4jTool
from app.services.agent_security import redact_sensitive_error
from app.services.automation import AutomationService
from app.services.events import ActivityEvent, DatasetChangeMonitor, LocalEventBus

load_dotenv()
QUERY_COUNT = Counter("datapilot_queries_total", "Total query requests")
ERROR_COUNT = Counter("datapilot_errors_total", "Total pipeline errors")
SQL_RETRY_COUNT = Counter("datapilot_sql_retries_total", "Total SQL self-correction retries")
SQL_FAILURE_COUNT = Counter("datapilot_sql_failures_total", "Total SQL failures after all retries")
STAGE_LATENCY = Histogram("datapilot_agent_latency_seconds", "Agent stage latency", ["stage"])
REPORT_GEN_LATENCY = Histogram("datapilot_report_generation_latency_seconds", "Dataset report generation latency seconds")
API_REQUEST_COUNT = Counter("datapilot_api_requests_total", "Total HTTP requests", ["method", "endpoint", "status"])
API_ERROR_COUNT = Counter("datapilot_api_errors_total", "Total HTTP error responses", ["method", "endpoint", "status"])
SQL_EXECUTION_LATENCY = Histogram("datapilot_sql_execution_seconds", "DuckDB SQL execution latency seconds")
UPLOAD_LATENCY = Histogram("datapilot_upload_processing_seconds", "Upload processing latency seconds")
AI_RESPONSE_LATENCY = Histogram("datapilot_ai_response_seconds", "End-to-end AI query response latency seconds")
ANOMALY_COUNT = Counter("datapilot_anomalies_detected_total", "Total anomalies detected")
WORKFLOW_FAILURE_COUNT = Counter("datapilot_workflow_failures_total", "Total n8n or scheduled workflow failures")
SYSTEM_HEALTH_GAUGE = Gauge("datapilot_system_health", "System health status (1=healthy, 0=degraded)")
SYSTEM_HEALTH_GAUGE.set(1)
UPLOAD_JOBS: dict[str, dict[str, Any]] = {}
UPLOAD_JOBS_LOCK = threading.Lock()
UPLOAD_JOB_DIR = Path("data/upload_jobs")
UPLOAD_PREVIEWS: dict[str, dict[str, Any]] = {}
UPLOAD_PREVIEWS_LOCK = threading.Lock()
UPLOAD_PREVIEW_DIR = Path("data/upload_previews")


class QueryRequest(BaseModel):
    """Request body for natural-language queries."""

    question: str = Field(..., max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)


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


class MLAnalyzeRequest(BaseModel):
    """Request body for running ML intelligence or root cause analysis on a table."""

    table_name: str
    task: str  # "anomaly" | "forecast" | "segment" | "churn" | "root_cause"
    date_col: str | None = None
    value_col: str | None = None
    target_col: str | None = None
    horizon: int = 6


class RelationshipModel(BaseModel):
    """Payload for creating or updating cross-table relationships."""

    id: str | None = None
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    confidence: float = 1.0
    overlap_ratio: float = 1.0
    cardinality: str = "many-to-one"
    status: str = "confirmed"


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


def resolve_ollama_model(requested_model: str, base_url: str = "http://localhost:11434") -> str:
    """Resolve model aliases like 'qwen' -> 'qwen2.5:7b', 'llama' -> 'llama3.2', etc."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=2)
        if resp.ok:
            available = [m.get("name", "") for m in resp.json().get("models", [])]
            if requested_model in available:
                return requested_model
            if f"{requested_model}:latest" in available:
                return f"{requested_model}:latest"
            for name in available:
                if requested_model.lower() in name.lower() or name.lower().startswith(requested_model.lower()):
                    LOGGER.info("Resolved requested model '%s' to installed Ollama model '%s'", requested_model, name)
                    return name
    except Exception as exc:
        LOGGER.warning("Could not query Ollama tags for model resolution: %s", exc)
    return requested_model


_INSECURE_NEO4J_PASSWORDS = {"", "datapilot", "neo4j", "password", "test", "admin", "changeme", "123456"}
_INSECURE_API_KEYS = {"", "datapilot", "secret", "password", "test", "admin", "changeme", "123456", "api-key"}
_MIN_API_KEY_LENGTH = 16
_MIN_NEO4J_PASSWORD_LENGTH = 12


def validate_deployment_security() -> None:
    """Enforce API/admin key and Neo4j credential requirements in non-local environments."""
    env = os.getenv("DATAPILOT_ENV", "development").strip().lower()
    api_key = os.getenv("DATAPILOT_API_KEY", "").strip()
    admin_key = os.getenv("DATAPILOT_ADMIN_KEY", "").strip()
    neo4j_pw = os.getenv("NEO4J_PASSWORD", "datapilot").strip()

    if env in {"production", "prod", "staging"}:
        errors: list[str] = []
        if not api_key:
            errors.append("DATAPILOT_API_KEY must be set")
        elif len(api_key) < _MIN_API_KEY_LENGTH or api_key.lower() in _INSECURE_API_KEYS:
            errors.append(f"DATAPILOT_API_KEY is too weak (minimum {_MIN_API_KEY_LENGTH} non-predictable characters)")

        if not admin_key:
            errors.append("DATAPILOT_ADMIN_KEY must be set")
        elif len(admin_key) < _MIN_API_KEY_LENGTH or admin_key.lower() in _INSECURE_API_KEYS:
            errors.append(f"DATAPILOT_ADMIN_KEY is too weak (minimum {_MIN_API_KEY_LENGTH} non-predictable characters)")

        if api_key and admin_key and hmac.compare_digest(api_key, admin_key):
            errors.append("DATAPILOT_ADMIN_KEY must be distinct from DATAPILOT_API_KEY")

        if neo4j_pw.lower() in _INSECURE_NEO4J_PASSWORDS or len(neo4j_pw) < _MIN_NEO4J_PASSWORD_LENGTH:
            errors.append(
                f"NEO4J_PASSWORD must be changed from defaults and be at least {_MIN_NEO4J_PASSWORD_LENGTH} characters"
            )

        if errors:
            raise RuntimeError(
                f"Insecure deployment configuration for DATAPILOT_ENV={env!r}: " + "; ".join(errors)
            )
    else:
        if not api_key or not admin_key:
            LOGGER.warning("DATAPILOT_API_KEY / DATAPILOT_ADMIN_KEY not set (local development mode).")
        if neo4j_pw.lower() in _INSECURE_NEO4J_PASSWORDS:
            LOGGER.warning("NEO4J_PASSWORD is using a default value; override before non-local deployment.")


class DataPilotApp:
    """Application dependencies and compiled LangGraph pipeline."""

    def __init__(self) -> None:
        validate_deployment_security()
        model_req = os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = resolve_ollama_model(model_req, base_url)
        LOGGER.info("DataPilotApp initialized with model: %s (requested: %s)", model, model_req)

        duckdb_tool = DuckDBTool(os.getenv("DUCKDB_PATH", "./data/datapilot.duckdb"))
        neo4j_tool = Neo4jTool(os.getenv("NEO4J_URI", "bolt://localhost:7687"), os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "datapilot"))
        planner = PlannerAgent(duckdb_tool, model, base_url, neo4j_tool=neo4j_tool)
        executor = ExecutorAgent(duckdb_tool, neo4j_tool, model=model, base_url=base_url)
        analyzer = AnalyzerAgent(model, base_url, os.getenv("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/datapilot-anomaly"))

        def planner_node(state: PipelineState) -> PipelineState:
            with STAGE_LATENCY.labels("planner").time():
                return planner.run(state)

        def executor_node(state: PipelineState) -> PipelineState:
            with STAGE_LATENCY.labels("executor").time():
                return executor.run(state)

        def analyzer_node(state: PipelineState) -> PipelineState:
            with STAGE_LATENCY.labels("analyzer").time():
                return analyzer.run(state)

        graph = StateGraph(PipelineState)
        graph.add_node("planner", planner_node)
        graph.add_node("executor", executor_node)
        graph.add_node("analyzer", analyzer_node)
        graph.add_edge(START, "planner")
        graph.add_edge("planner", "executor")
        graph.add_edge("executor", "analyzer")
        graph.add_edge("analyzer", END)
        self.pipeline = graph.compile()
        self.duckdb_tool = duckdb_tool
        self.neo4j_tool = neo4j_tool
        self.event_bus = LocalEventBus(duckdb_tool.database_path)
        self.change_monitor = DatasetChangeMonitor()
        self.automation = AutomationService(duckdb_tool.database_path, alert_router=analyzer.alert_router)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Create and dispose shared database, pipeline, and real-time monitor dependencies."""
    dp = DataPilotApp()
    application.state.datapilot = dp
    from app.services import upload_store
    upload_store.mark_interrupted_jobs_failed(dp.duckdb_tool.database_path)
    dp.event_bus.ws_manager.set_loop(asyncio.get_running_loop())
    dp.change_monitor.seed_snapshot(dp.duckdb_tool)

    poll_interval = float(os.getenv("MONITOR_POLL_INTERVAL_SECONDS", "10"))
    stop_event = asyncio.Event()

    async def _poll_loop() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_interval)
                break
            except asyncio.TimeoutError:
                try:
                    dp.change_monitor.check_for_changes(dp.duckdb_tool, dp.event_bus)
                    dp.automation.evaluate_monitors(dp.duckdb_tool, publisher=dp.event_bus)
                    dp.automation.run_due_schedules(dp.duckdb_tool, publisher=dp.event_bus)
                except Exception as exc:
                    LOGGER.debug("Background monitor poll error: %s", exc)

    monitor_task = asyncio.create_task(_poll_loop())
    yield
    stop_event.set()
    monitor_task.cancel()
    try:
        await monitor_task
    except asyncio.CancelledError:
        pass
    application.state.datapilot.neo4j_tool.close()


app = FastAPI(title="DataPilot AI", version="0.1.0", lifespan=lifespan)


_PUBLIC_HTTP_PATHS = {"/health", "/metrics"}


def _extract_token(x_api_key: str | None, authorization: str | None) -> str | None:
    """Extract an API token from X-API-Key or Authorization Bearer header."""
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _is_valid_api_token(token: str | None) -> bool:
    """Validate token against DATAPILOT_API_KEY (or DATAPILOT_ADMIN_KEY if configured)."""
    expected = os.getenv("DATAPILOT_API_KEY", "").strip()
    if not expected:
        return True
    if not token:
        return False
    if hmac.compare_digest(token, expected):
        return True
    admin_expected = os.getenv("DATAPILOT_ADMIN_KEY", "").strip()
    return bool(admin_expected) and hmac.compare_digest(token, admin_expected)


def require_api_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce API key authentication when DATAPILOT_API_KEY is configured."""
    expected = os.getenv("DATAPILOT_API_KEY", "").strip()
    if not expected:
        return
    token = _extract_token(x_api_key, authorization)
    if not _is_valid_api_token(token):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def require_admin_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce admin API key authentication for destructive operations."""
    expected = (os.getenv("DATAPILOT_ADMIN_KEY", "") or os.getenv("DATAPILOT_API_KEY", "")).strip()
    if not expected:
        return
    token = _extract_token(x_api_key, authorization)
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Admin privileges required.")


def _metric_endpoint_label(request: Request) -> str:
    """Return bounded route template path for Prometheus labels (avoids high-cardinality IDs)."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if route_path:
        return str(route_path)
    if request.url.path in _PUBLIC_HTTP_PATHS:
        return request.url.path
    return "/__unmatched__"


@app.middleware("http")
async def prometheus_http_middleware(request: Request, call_next: Any):
    """Enforce centralized API key auth (except public probes) and record Prometheus metrics."""
    path = request.url.path
    if path not in _PUBLIC_HTTP_PATHS:
        token = _extract_token(
            request.headers.get("x-api-key"),
            request.headers.get("authorization"),
        )
        if not _is_valid_api_token(token):
            response = JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key."},
            )
            endpoint = _metric_endpoint_label(request)
            API_REQUEST_COUNT.labels(request.method, endpoint, "401").inc()
            API_ERROR_COUNT.labels(request.method, endpoint, "401").inc()
            return response

    response = await call_next(request)
    endpoint = _metric_endpoint_label(request)
    status = str(response.status_code)
    API_REQUEST_COUNT.labels(request.method, endpoint, status).inc()
    if response.status_code >= 400:
        API_ERROR_COUNT.labels(request.method, endpoint, status).inc()
    return response


@app.post("/query", dependencies=[Depends(require_api_auth)])
def query(request: QueryRequest) -> JSONResponse:
    """Run the Planner -> Executor -> Analyzer pipeline."""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    QUERY_COUNT.inc()
    q_started = time.perf_counter()
    try:
        raw_result = app.state.datapilot.pipeline.invoke(
            {"question": request.question, "history": request.history[-8:]}
        )
        AI_RESPONSE_LATENCY.observe(time.perf_counter() - q_started)
        if raw_result.get("anomaly"):
            ANOMALY_COUNT.inc()
        safe_result = jsonable_encoder(
            dict(raw_result),
            custom_encoder={
                pd.Timestamp: lambda ts: ts.isoformat(),
            },
        )
        try:
            plan_tables = safe_result.get("plan", {}).get("tables", []) if isinstance(safe_result.get("plan"), dict) else []
            primary_table = plan_tables[0] if plan_tables else ""
            if len(plan_tables) > 1:
                primary_table = ",".join(plan_tables)
            saved_hist = app.state.datapilot.duckdb_tool.save_analysis_history({
                "table_name": primary_table,
                "question": request.question,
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
            LOGGER.warning("Could not persist analysis history: %s", hist_exc)

        try:
            bus = app.state.datapilot.event_bus
            plan_tables = safe_result.get("plan", {}).get("tables", []) if isinstance(safe_result.get("plan"), dict) else []
            tbl_label = ", ".join(plan_tables) if plan_tables else None
            bus.publish(ActivityEvent(
                event_type="analysis_completed",
                title="Analysis completed",
                message=f"Question answered ({len(safe_result.get('results') or [])} rows): {request.question}",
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
            LOGGER.debug("Event emission failed on /query: %s", ev_exc)

        return JSONResponse(content=safe_result)
    except Exception as exc:
        from app.services.agent_security import redact_sensitive_error
        ERROR_COUNT.inc()
        LOGGER.exception("Pipeline invocation failed for question '%s': %s", request.question, exc)
        raise HTTPException(status_code=500, detail=redact_sensitive_error(str(exc))) from exc


@app.post("/query/drilldown")
def query_drilldown(request: DrilldownRequest) -> JSONResponse:
    """Execute a validated read-only drill-down query and return updated chart and KPI cards."""
    from app.services.dashboard import (
        build_drilldown_sql,
        compute_kpi_cards,
        detect_hierarchy,
        recommend_chart_spec,
    )

    tool = app.state.datapilot.duckdb_tool
    table_cols_map = tool.get_table_columns_map(force_refresh=True)
    if request.table_name not in table_cols_map:
        raise HTTPException(status_code=404, detail=f"Table '{request.table_name}' not found.")

    cols = table_cols_map[request.table_name]
    try:
        sql = build_drilldown_sql(
            table_name=request.table_name,
            table_columns=cols,
            filters=request.filters,
            group_by=request.group_by,
            metric_col=request.metric_col,
            limit=request.limit,
        )
        results = tool.execute_read_only(sql)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Drilldown query failed for table '%s': %s", request.table_name, exc)
        raise HTTPException(status_code=500, detail=f"Drilldown query failed: {redact_sensitive_error(str(exc))}") from exc

    res_cols = list(results[0].keys()) if results else []
    res_df = pd.DataFrame(results) if results else pd.DataFrame()
    chart = recommend_chart_spec(results, res_cols)
    kpi_cards = compute_kpi_cards(res_df)
    hierarchy = detect_hierarchy(cols)
    return JSONResponse(
        content=jsonable_encoder(
            {
                "table_name": request.table_name,
                "filters": request.filters,
                "group_by": request.group_by,
                "sql": sql,
                "results": results,
                "columns": res_cols,
                "chart": chart,
                "kpi_cards": kpi_cards,
                "hierarchy": hierarchy,
            },
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@app.post("/sql", dependencies=[Depends(require_api_auth)])
def execute_sql_endpoint(request: SQLQueryRequest) -> JSONResponse:
    """Execute a validated read-only SQL query against DuckDB."""
    from app.services.sql_guardrails import SQLValidationError, validate_sql

    raw_sql = request.sql.strip()
    if not raw_sql:
        raise HTTPException(status_code=422, detail="SQL query must not be empty.")

    tool = app.state.datapilot.duckdb_tool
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
        LOGGER.warning("SQL execution failed: %s", exc)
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


def load_uploaded_file(file: Any, filename: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Load DataFrame from file path or file-like object using unified ingestion validation."""
    from app.services.ingestion import load_tabular_file

    if isinstance(file, (str, Path)):
        return load_tabular_file(file, filename=filename, sheet_name=sheet_name, enforce_limits=False).df

    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        data = file.read() if hasattr(file, "read") else bytes(file)
        tmp.write(data)
    try:
        return load_tabular_file(tmp_path, filename=filename, sheet_name=sheet_name, enforce_limits=False).df
    finally:
        tmp_path.unlink(missing_ok=True)


def _assemble_upload_result(
    table_name: str,
    df_raw: pd.DataFrame,
    report: Any,
    cleaning_report: dict[str, Any],
    ingestion_meta: dict[str, Any],
    duckdb_tool: Any,
    rows_clean: int,
) -> dict[str, Any]:
    """Build the unified upload/report payload and persist to DuckDB _dataset_reports."""
    report_dict = report.to_dict()
    duckdb_tool.last_dataset_report = report_dict
    duckdb_tool.last_cleaning_report = cleaning_report

    from app.services.schema_profile import build_schema_profile
    schema_prof = build_schema_profile(duckdb_tool.database_path, table_name)

    raw_qs = float(cleaning_report.get("raw_score", 100))
    clean_qs = float(cleaning_report.get("clean_score", 100))
    dupes_cnt = int(cleaning_report.get("duplicates_removed", 0))
    issues = list(cleaning_report.get("issues", []))
    suggestions = list(cleaning_report.get("suggestions", []))

    for c in schema_prof.get("columns", []):
        if c.get("null_pct", 0) > 10.0 and not any(
            iss.get("column") == c["name"] and "missing" in iss.get("description", "").lower()
            for iss in issues
        ):
            issues.append({
                "severity": "high" if c["null_pct"] > 30 else "medium",
                "column": c["name"],
                "description": f"High null rate: {c['null_pct']:.1f}% missing values.",
                "suggestion": "Impute missing values or review upstream ingestion.",
            })

    classification = getattr(report, "classification", {})
    likely_kpis = classification.get("value_columns", [])
    likely_dims = classification.get("group_columns", [])
    suggested_qs = [
        "What is this dataset about?",
        "What are the key statistical trends?",
        "Identify anomalies or unusual values",
        f"Show top 5 records by {likely_kpis[0]}" if likely_kpis else "Show top 5 records",
        f"Compare distributions across {likely_dims[0]}" if likely_dims else "Summarize main characteristics",
    ]
    domain_name = str(getattr(report, "dataset_type", report_dict.get("dataset_type", "General"))).title()

    unified_report = {
        **report_dict,
        "table_name": table_name,
        "rows_raw": len(df_raw),
        "rows_clean": rows_clean,
        "columns_count": len(df_raw.columns),
        "ingestion": ingestion_meta,
        "quality": {
            "raw_score": int(round(raw_qs)),
            "clean_score": int(round(clean_qs)),
            "issues": issues,
            "suggestions": suggestions,
        },
        "domain": {
            "domain": domain_name,
            "confidence": classification.get("confidence", 0.9),
            "reason": classification.get("reasoning", f"Identified as {domain_name} dataset based on schema and semantic column patterns."),
            "likely_kpis": likely_kpis,
            "likely_dimensions": likely_dims,
            "suggested_questions": suggested_qs,
        },
        "profile": schema_prof,
        "quality_health": report_dict.get("quality_health") or schema_prof.get("quality_health") or {},
        "cleaning_summary": {
            "rows_before": len(df_raw),
            "rows_after": rows_clean,
            "duplicates_removed": dupes_cnt,
            "raw_vs_clean": cleaning_report.get("raw_vs_clean", {}),
            "audit_trail": cleaning_report.get("audit_trail", []),
            "columns_renamed": cleaning_report.get("columns_renamed", {}),
            "type_conversions": cleaning_report.get("type_conversions", []),
            "suggestions": suggestions,
        },
    }

    version = duckdb_tool.save_dataset_report(table_name, unified_report)
    unified_report["version"] = version
    try:
        from app.services.versioning import save_version_snapshot
        with duckdb.connect(duckdb_tool.database_path) as conn:
            df_clean_snap = conn.execute(f'SELECT * FROM "{table_name}"').fetchdf()
        save_version_snapshot(duckdb_tool.database_path, table_name, version, df_clean_snap)
    except Exception as snap_exc:
        LOGGER.debug("Could not save version snapshot for %s v%s: %s", table_name, version, snap_exc)
    duckdb_tool.last_dataset_report = unified_report
    duckdb_tool._invalidate_caches()
    LOGGER.info("upload stage=report_persistence table=%s version=%s", table_name, version)

    return {
        "table": table_name,
        "rows": rows_clean,
        "ingestion": ingestion_meta,
        "cleaning": {
            "raw_score": raw_qs,
            "clean_score": clean_qs,
            "quality_score": clean_qs,
            "rows_before": len(df_raw),
            "rows_after": rows_clean,
            "duplicates_removed": dupes_cnt,
            "columns_renamed": cleaning_report.get("columns_renamed", {}),
            "type_conversions": cleaning_report.get("type_conversions", []),
            "raw_vs_clean": cleaning_report.get("raw_vs_clean", {}),
            "audit_trail": cleaning_report.get("audit_trail", []),
            "suggestions": suggestions,
            "issues": issues,
        },
        "report": unified_report,
    }


def _process_disk_upload(
    source_path: Path,
    filename: str,
    duckdb_tool: Any,
    neo4j_tool: Any = None,
    sheet_name: str | None = None,
    precomputed_cleaning: Any = None,
    precomputed_ingestion: Any = None,
    table_name_override: str | None = None,
) -> dict[str, Any]:
    """Process an already-stored file on disk through ingestion, cleaning, DuckDB persistence, and report assembly."""
    from app.analysis.pipeline import AutoAnalysisPipeline
    from app.services.cleaning import clean_dataset, sanitize_table_name
    from app.services.ingestion import IngestionError, load_tabular_file, validate_file_extension

    suffix = validate_file_extension(filename)
    existing_tables = duckdb_tool.list_tables()
    if table_name_override:
        table_name = sanitize_table_name(table_name_override)
    else:
        table_name = sanitize_table_name(Path(filename or "uploaded").stem, existing_tables)

    # Persist the untouched raw file on disk
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_disk_path = raw_dir / f"{table_name}_raw{suffix}"
    shutil.copy2(source_path, raw_disk_path)

    try:
        parse_started = time.perf_counter()
        ingestion_res = precomputed_ingestion or load_tabular_file(
            raw_disk_path, filename=filename, sheet_name=sheet_name, enforce_limits=True
        )
        df_raw = ingestion_res.df
        LOGGER.info(
            "upload stage=parsing file=%s rows=%d columns=%d elapsed=%.3fs",
            filename,
            len(df_raw),
            len(df_raw.columns),
            time.perf_counter() - parse_started,
        )

        cleaning_res = precomputed_cleaning or clean_dataset(df_raw, table_name)
        pipeline = AutoAnalysisPipeline(
            duckdb_path=duckdb_tool.database_path,
            neo4j_tool=neo4j_tool,
            duckdb_tool=duckdb_tool,
        )
        report = pipeline.run(
            df_raw,
            table_name=table_name,
            neo4j_tool=neo4j_tool,
            cleaning_result=cleaning_res,
        )

        with duckdb.connect(duckdb_tool.database_path) as conn:
            rows = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]

        ingestion_meta = {
            "filename": filename,
            "format": ingestion_res.file_format,
            "file_size_bytes": ingestion_res.file_size_bytes,
            "encoding": ingestion_res.encoding,
            "delimiter": ingestion_res.delimiter,
            "available_sheets": ingestion_res.available_sheets,
            "selected_sheet": ingestion_res.selected_sheet,
        }
        return _assemble_upload_result(
            table_name=table_name,
            df_raw=df_raw,
            report=report,
            cleaning_report=cleaning_res.report,
            ingestion_meta=ingestion_meta,
            duckdb_tool=duckdb_tool,
            rows_clean=rows,
        )
    except IngestionError:
        raise
    except Exception as exc:
        LOGGER.exception("Upload & auto-analysis pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to process and analyze dataset: {redact_sensitive_error(str(exc))}") from exc


def _db_path() -> str:
    """Return the active DuckDB database path."""
    dp = getattr(app.state, "datapilot", None)
    if dp is not None and getattr(dp, "duckdb_tool", None) is not None:
        return dp.duckdb_tool.database_path
    return os.getenv("DUCKDB_PATH", "./data/datapilot.duckdb")


def _create_upload_job(job: dict[str, Any]) -> None:
    """Persist a new upload job in both in-memory cache and DuckDB."""
    from app.services import upload_store

    with UPLOAD_JOBS_LOCK:
        UPLOAD_JOBS[job["job_id"]] = dict(job)
    upload_store.create_job(_db_path(), job)


def _update_upload_job(job_id: str, **updates: Any) -> None:
    """Update an upload job record atomically in memory and DuckDB."""
    from app.services import upload_store

    with UPLOAD_JOBS_LOCK:
        job = UPLOAD_JOBS.get(job_id)
        if job is not None:
            job.update(updates)
    upload_store.update_job(_db_path(), job_id, **updates)


def _prune_upload_jobs(max_jobs: int = 100) -> None:
    """Keep both in-memory and DuckDB job registries bounded."""
    from app.services import upload_store

    with UPLOAD_JOBS_LOCK:
        if len(UPLOAD_JOBS) > max_jobs:
            finished = sorted(
                (
                    (job.get("finished_at", job.get("created_at", 0)), key)
                    for key, job in UPLOAD_JOBS.items()
                    if job.get("status") in {"completed", "failed"}
                )
            )
            for _, key in finished[: max(0, len(UPLOAD_JOBS) - max_jobs)]:
                UPLOAD_JOBS.pop(key, None)
    upload_store.prune_jobs(_db_path(), max_jobs=max_jobs)


def _run_upload_job(
    job_id: str,
    saved_files: list[tuple[str, str]],
    sheet_name: str | None = None,
    precomputed: list[tuple[Any, Any]] | None = None,
    table_name_override: str | None = None,
) -> None:
    """Process saved uploads outside the HTTP request lifecycle."""
    started = time.perf_counter()
    _update_upload_job(job_id, status="running", stage="processing", started_at=time.time())
    try:
        tool = app.state.datapilot.duckdb_tool
        neo4j_tool = app.state.datapilot.neo4j_tool
        processed: list[dict[str, Any]] = []

        for index, (path, filename) in enumerate(saved_files, start=1):
            stage_started = time.perf_counter()
            _update_upload_job(job_id, stage=f"processing {filename}", completed_files=index - 1)
            pre_cleaning, pre_ingestion = (
                precomputed[index - 1] if precomputed and index - 1 < len(precomputed) else (None, None)
            )
            processed.append(
                _process_disk_upload(
                    Path(path),
                    filename,
                    tool,
                    neo4j_tool=neo4j_tool,
                    sheet_name=sheet_name,
                    precomputed_cleaning=pre_cleaning,
                    precomputed_ingestion=pre_ingestion,
                    table_name_override=table_name_override if len(saved_files) == 1 else None,
                )
            )
            LOGGER.info(
                "upload_job=%s stage=file_processing file=%s elapsed=%.3fs",
                job_id,
                filename,
                time.perf_counter() - stage_started,
            )

        relationship_started = time.perf_counter()
        _update_upload_job(job_id, stage="detecting relationships", completed_files=len(processed))
        try:
            detected_rels = tool.detect_relationships(auto_persist=True)
        except Exception as exc:
            LOGGER.exception("upload_job=%s relationship detection failed", job_id)
            detected_rels = []
            _update_upload_job(job_id, warning=f"Relationship detection failed: {redact_sensitive_error(str(exc))}")
        LOGGER.info(
            "upload_job=%s stage=relationship_detection elapsed=%.3fs",
            job_id,
            time.perf_counter() - relationship_started,
        )

        confirmed_rels = tool.get_relationships()
        try:
            neo4j_tool.sync_relationships(tool.get_relationships())
        except Exception as exc:
            LOGGER.warning("upload_job=%s Neo4j relationship sync failed: %s", job_id, exc)
        if len(processed) == 1:
            result = {
                **processed[0],
                "relationships": confirmed_rels,
                "detected_relationships": detected_rels,
            }
        else:
            result = {
                "tables": [item["table"] for item in processed],
                "uploaded": processed,
                "relationships": confirmed_rels,
                "detected_relationships": detected_rels,
            }

        elapsed = time.perf_counter() - started
        UPLOAD_LATENCY.observe(elapsed)
        LOGGER.info("upload_job=%s completed files=%d elapsed=%.3fs", job_id, len(processed), elapsed)

        try:
            bus = app.state.datapilot.event_bus
            monitor = app.state.datapilot.change_monitor
            for item in processed:
                tbl = item["table"]
                rows_cnt = item["rows"]
                qs = float(item.get("cleaning", {}).get("clean_score", 100))
                bus.publish(ActivityEvent(
                    event_type="dataset_uploaded",
                    title=f"Dataset '{tbl}' uploaded",
                    message=f"Loaded {rows_cnt:,} clean rows into '{tbl}'.",
                    table_name=tbl,
                    severity="info",
                    metadata={"rows": rows_cnt, "quality_score": qs},
                ))
                bus.publish(ActivityEvent(
                    event_type="automated_report_generated",
                    title=f"Automated report generated for '{tbl}'",
                    message=f"Profiled '{tbl}' (Quality Score: {qs:.0f}/100).",
                    table_name=tbl,
                    severity="info",
                    metadata={"quality_score": qs},
                ))
                if qs < 70:
                    bus.publish(ActivityEvent(
                        event_type="kpi_threshold_breached",
                        title=f"Low quality score on '{tbl}'",
                        message=f"Dataset quality score {qs:.0f}/100 is below 70.",
                        table_name=tbl,
                        severity="warning",
                        metadata={"metric": "quality_score", "observed": qs, "threshold": 70},
                    ))
            monitor.check_for_changes(tool, bus)
        except Exception as ev_exc:
            LOGGER.debug("Upload event emission failed: %s", ev_exc)

        _update_upload_job(
            job_id,
            status="completed",
            stage="completed",
            completed_files=len(processed),
            result=jsonable_encoder(result, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}),
            finished_at=time.time(),
            elapsed_seconds=round(elapsed, 3),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        LOGGER.exception("upload_job=%s failed after %.3fs", job_id, elapsed)
        _update_upload_job(
            job_id,
            status="failed",
            stage="failed",
            error=redact_sensitive_error(str(exc)),
            finished_at=time.time(),
            elapsed_seconds=round(elapsed, 3),
        )
    finally:
        for path, _ in saved_files:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Could not remove temporary upload file %s", path)
        if saved_files:
            try:
                Path(saved_files[0][0]).parent.rmdir()
            except OSError:
                LOGGER.warning("Could not remove temporary upload directory for job %s", job_id)


async def _save_upload_with_limit(item: UploadFile, destination: Path, max_bytes: int) -> int:
    """Stream an UploadFile to disk while enforcing the maximum byte limit."""
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB
    with open(destination, "wb") as out:
        while True:
            chunk = await item.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                max_mb = max_bytes / (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{item.filename}' exceeds maximum allowed limit ({max_mb:.1f} MB).",
                )
            out.write(chunk)
    if total_bytes == 0:
        raise HTTPException(status_code=422, detail=f"Uploaded file '{item.filename}' is empty (0 bytes).")
    return total_bytes


def _prune_upload_previews(max_previews: int = 50) -> None:
    """Keep the in-memory preview registry bounded and clean up stale temp files."""
    with UPLOAD_PREVIEWS_LOCK:
        if len(UPLOAD_PREVIEWS) <= max_previews:
            return
        oldest = sorted((item.get("created_at", 0), key) for key, item in UPLOAD_PREVIEWS.items())
        for _, key in oldest[: max(0, len(UPLOAD_PREVIEWS) - max_previews)]:
            entry = UPLOAD_PREVIEWS.pop(key, None)
            if entry and entry.get("file_path"):
                Path(entry["file_path"]).unlink(missing_ok=True)


@app.post("/upload/preview")
async def upload_preview(
    file: UploadFile = File(...),
    sheet_name: str | None = Form(None),
) -> JSONResponse:
    """Validate, parse, and run cleaning preview without committing to DuckDB."""
    from app.mcp.duckdb_tool import frame_to_serializable_records
    from app.services.cleaning import clean_dataset, sanitize_table_name
    from app.services.ingestion import IngestionError, get_upload_limits, load_tabular_file, validate_file_extension

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    try:
        validate_file_extension(file.filename)
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    max_bytes, _, _ = get_upload_limits()
    preview_id = uuid.uuid4().hex
    preview_dir = UPLOAD_PREVIEW_DIR / preview_id
    preview_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(file.filename).name
    destination = preview_dir / filename

    try:
        await _save_upload_with_limit(file, destination, max_bytes)
        ingestion_res = load_tabular_file(destination, filename=filename, sheet_name=sheet_name, enforce_limits=True)
    except HTTPException:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        raise
    except IngestionError as exc:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        LOGGER.warning("Upload preview parse failed: %s", exc)
        raise HTTPException(status_code=400, detail=f"Could not parse uploaded file: {redact_sensitive_error(str(exc))}") from exc

    tool = app.state.datapilot.duckdb_tool
    table_name = sanitize_table_name(Path(filename).stem, tool.list_tables())
    cleaning_res = clean_dataset(ingestion_res.df, table_name)

    _prune_upload_previews()
    created_at = time.time()
    ttl_seconds = float(os.getenv("UPLOAD_PREVIEW_TTL_SECONDS", "3600"))
    with UPLOAD_PREVIEWS_LOCK:
        UPLOAD_PREVIEWS[preview_id] = {
            "preview_id": preview_id,
            "file_path": str(destination),
            "filename": filename,
            "sheet_name": ingestion_res.selected_sheet,
            "table_name": table_name,
            "ingestion_res": ingestion_res,
            "cleaning_res": cleaning_res,
            "created_at": created_at,
        }
    from app.services import upload_store

    upload_store.create_preview(
        _db_path(),
        {
            "preview_id": preview_id,
            "file_path": str(destination),
            "filename": filename,
            "sheet_name": ingestion_res.selected_sheet,
            "table_name": table_name,
            "status": "pending",
            "created_at": created_at,
        },
        ttl_seconds=ttl_seconds,
    )

    payload = {
        "preview_id": preview_id,
        "table_name": table_name,
        "ingestion": {
            "filename": filename,
            "format": ingestion_res.file_format,
            "file_size_bytes": ingestion_res.file_size_bytes,
            "encoding": ingestion_res.encoding,
            "delimiter": ingestion_res.delimiter,
            "available_sheets": ingestion_res.available_sheets,
            "selected_sheet": ingestion_res.selected_sheet,
        },
        "raw_shape": [int(ingestion_res.df.shape[0]), int(ingestion_res.df.shape[1])],
        "clean_shape": [int(cleaning_res.cleaned_df.shape[0]), int(cleaning_res.cleaned_df.shape[1])],
        "raw_sample": frame_to_serializable_records(ingestion_res.df.head(5)),
        "clean_sample": frame_to_serializable_records(cleaning_res.cleaned_df.head(5)),
        "cleaning": cleaning_res.report,
        "warnings": cleaning_res.warnings,
    }
    return JSONResponse(
        status_code=200,
        content=jsonable_encoder(payload, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}),
    )


@app.post("/upload/approve/{preview_id}")
def approve_upload_preview(preview_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    """Approve a cleaning preview and commit the dataset into DuckDB and AutoAnalysisPipeline."""
    from app.services import upload_store

    outcome, preview = upload_store.claim_preview(_db_path(), preview_id, "approved")
    with UPLOAD_PREVIEWS_LOCK:
        mem_preview = UPLOAD_PREVIEWS.pop(preview_id, None)

    if outcome == "not_found" or preview is None:
        raise HTTPException(status_code=404, detail=f"Upload preview '{preview_id}' was not found.")
    if outcome == "expired":
        raise HTTPException(status_code=410, detail=f"Upload preview '{preview_id}' has expired.")
    if outcome == "already_processed":
        raise HTTPException(
            status_code=409,
            detail=f"Upload preview '{preview_id}' has already been {preview.get('status', 'processed')}.",
        )

    job_id = uuid.uuid4().hex
    saved_files = [(preview["file_path"], preview["filename"])]
    _prune_upload_jobs()
    _create_upload_job(
        {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "total_files": 1,
            "completed_files": 0,
            "created_at": time.time(),
        }
    )
    precomputed = (
        [(mem_preview.get("cleaning_res"), mem_preview.get("ingestion_res"))]
        if mem_preview is not None
        else None
    )
    background_tasks.add_task(
        _run_upload_job,
        job_id,
        saved_files,
        preview.get("sheet_name"),
        precomputed,
    )
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "total_files": 1,
            "status_url": f"/jobs/{job_id}",
            "result_url": f"/jobs/{job_id}/result",
        },
    )


@app.post("/upload/reject/{preview_id}")
def reject_upload_preview(preview_id: str) -> dict[str, str]:
    """Discard a cleaning preview and remove its temporary file."""
    from app.services import upload_store

    outcome, preview = upload_store.claim_preview(_db_path(), preview_id, "rejected")
    with UPLOAD_PREVIEWS_LOCK:
        UPLOAD_PREVIEWS.pop(preview_id, None)

    if outcome == "not_found" or preview is None:
        raise HTTPException(status_code=404, detail=f"Upload preview '{preview_id}' was not found.")
    if outcome == "expired":
        raise HTTPException(status_code=410, detail=f"Upload preview '{preview_id}' has expired.")
    if outcome == "already_processed":
        raise HTTPException(
            status_code=409,
            detail=f"Upload preview '{preview_id}' has already been {preview.get('status', 'processed')}.",
        )

    file_path = Path(preview["file_path"])
    file_path.unlink(missing_ok=True)
    try:
        file_path.parent.rmdir()
    except OSError:
        pass
    return {"message": f"Upload preview '{preview_id}' discarded."}


@app.post("/upload", dependencies=[Depends(require_api_auth)])
async def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(None),
    files: list[UploadFile] | None = File(None),
    sheet_name: str | None = Form(None),
    table_name: str | None = Form(None),
) -> JSONResponse:
    """Accept uploads and return a job ID while analysis runs in the background."""
    from app.services.ingestion import IngestionError, get_upload_limits, validate_file_extension

    upload_items: list[UploadFile] = []
    if file is not None and file.filename:
        upload_items.append(file)
    if files:
        for f in files:
            if f is not None and f.filename and f not in upload_items:
                upload_items.append(f)

    if not upload_items:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    for item in upload_items:
        try:
            validate_file_extension(item.filename or "")
        except IngestionError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    max_bytes, _, _ = get_upload_limits()
    job_id = uuid.uuid4().hex
    job_dir = UPLOAD_JOB_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[tuple[str, str]] = []
    try:
        for index, item in enumerate(upload_items):
            filename = Path(item.filename or f"upload_{index}.csv").name
            destination = job_dir / f"{index}_{filename}"
            await _save_upload_with_limit(item, destination, max_bytes)
            saved_files.append((str(destination), filename))
    except HTTPException:
        for path, _ in saved_files:
            Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass
        raise
    except Exception as exc:
        for path, _ in saved_files:
            Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass
        LOGGER.warning("Could not store uploaded files: %s", exc)
        raise HTTPException(status_code=400, detail=f"Could not store uploaded files: {redact_sensitive_error(str(exc))}") from exc

    _prune_upload_jobs()
    _create_upload_job(
        {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "total_files": len(saved_files),
            "completed_files": 0,
            "created_at": time.time(),
        }
    )
    background_tasks.add_task(_run_upload_job, job_id, saved_files, sheet_name, None, table_name)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "total_files": len(saved_files),
            "status_url": f"/jobs/{job_id}",
            "result_url": f"/jobs/{job_id}/result",
        },
    )


@app.get("/jobs/{job_id}")
def get_upload_job(job_id: str) -> JSONResponse:
    """Return upload job progress and failure details."""
    from app.services import upload_store

    with UPLOAD_JOBS_LOCK:
        job = UPLOAD_JOBS.get(job_id)
        if job is not None:
            return JSONResponse(content={key: value for key, value in job.items() if key != "result"})

    job = upload_store.get_job(_db_path(), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Upload job '{job_id}' was not found.")
    return JSONResponse(content={key: value for key, value in job.items() if key != "result"})


@app.get("/jobs/{job_id}/result")
def get_upload_job_result(job_id: str) -> JSONResponse:
    """Return completed upload analysis results."""
    from app.services import upload_store

    with UPLOAD_JOBS_LOCK:
        job = UPLOAD_JOBS.get(job_id)
    if job is None:
        job = upload_store.get_job(_db_path(), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Upload job '{job_id}' was not found.")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Upload job is {job['status']}.")
    return JSONResponse(content=job["result"])


# ------------------------------------------------------------------
# Cross-table Relationship Management Endpoints
# ------------------------------------------------------------------

@app.get("/relationships")
def list_relationships(status: str | None = None) -> JSONResponse:
    """Retrieve detected or confirmed cross-table relationships."""
    rels = app.state.datapilot.duckdb_tool.get_relationships(status=status)
    return JSONResponse(
        content=jsonable_encoder(
            rels,
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@app.post("/relationships/detect")
def trigger_relationship_detection() -> JSONResponse:
    """Trigger cross-table foreign key relationship detection on all user tables."""
    detected = app.state.datapilot.duckdb_tool.detect_relationships(auto_persist=True)
    app.state.datapilot.neo4j_tool.sync_relationships(app.state.datapilot.duckdb_tool.get_relationships())
    return JSONResponse(
        content=jsonable_encoder(
            detected,
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@app.post("/relationships")
def create_or_update_relationship(rel: RelationshipModel) -> dict[str, str]:
    """Create or update a cross-table relationship."""
    rel_dict = rel.model_dump() if hasattr(rel, "model_dump") else rel.dict()
    app.state.datapilot.duckdb_tool.save_relationship(rel_dict)
    app.state.datapilot.neo4j_tool.sync_relationships(app.state.datapilot.duckdb_tool.get_relationships())
    return {"message": "Relationship saved successfully.", "id": rel.id or f"{rel.from_table}.{rel.from_column}->{rel.to_table}.{rel.to_column}"}


@app.post("/relationships/{rel_id:path}/confirm")
def confirm_relationship(rel_id: str) -> dict[str, str]:
    """Confirm a detected cross-table relationship."""
    app.state.datapilot.duckdb_tool.update_relationship_status(rel_id, "confirmed")
    app.state.datapilot.neo4j_tool.sync_relationships(app.state.datapilot.duckdb_tool.get_relationships())
    return {"message": f"Relationship '{rel_id}' confirmed."}


@app.post("/relationships/{rel_id:path}/reject")
def reject_relationship(rel_id: str) -> dict[str, str]:
    """Reject a detected cross-table relationship."""
    app.state.datapilot.duckdb_tool.update_relationship_status(rel_id, "rejected")
    app.state.datapilot.neo4j_tool.sync_relationships([{"id": rel_id, "from_table": "", "from_column": "", "to_table": "", "to_column": "", "status": "rejected"}])
    return {"message": f"Relationship '{rel_id}' rejected."}


@app.delete("/relationships/{rel_id:path}", dependencies=[Depends(require_admin_auth)])
def delete_relationship_endpoint(rel_id: str) -> dict[str, str]:
    """Delete a cross-table relationship."""
    app.state.datapilot.duckdb_tool.delete_relationship(rel_id)
    app.state.datapilot.neo4j_tool.delete_relationship_edge(rel_id)
    return {"message": f"Relationship '{rel_id}' deleted."}


@app.get("/datasets")
def list_datasets() -> JSONResponse:
    """Return all loaded user datasets with report summaries."""
    summaries = app.state.datapilot.duckdb_tool.get_all_dataset_summaries()
    return JSONResponse(
        content=jsonable_encoder(
            summaries,
            custom_encoder={
                pd.Timestamp: lambda ts: ts.isoformat(),
            },
        )
    )


@app.get("/datasets/{name}/report")
def get_dataset_report(name: str, version: int | None = None) -> JSONResponse:
    """Return JSON dataset report for a table."""
    with REPORT_GEN_LATENCY.time():
        report = app.state.datapilot.duckdb_tool.get_dataset_report(name, version=version)
        if not report:
            raise HTTPException(status_code=404, detail=f"No report found for dataset '{name}'.")
        return JSONResponse(
            content=jsonable_encoder(
                report,
                custom_encoder={
                    pd.Timestamp: lambda ts: ts.isoformat(),
                },
            )
        )


@app.get("/datasets/{name}/report.html", response_class=HTMLResponse)
def get_dataset_report_html(name: str, version: int | None = None) -> HTMLResponse:
    """Return self-contained HTML report with inline CSS."""
    from app.services.report_renderer import render_report_html

    with REPORT_GEN_LATENCY.time():
        report = app.state.datapilot.duckdb_tool.get_dataset_report(name, version=version)
        if not report:
            raise HTTPException(status_code=404, detail=f"No report found for dataset '{name}'.")
        html_content = render_report_html(report)
        return HTMLResponse(content=html_content)


@app.delete("/datasets/{name}", dependencies=[Depends(require_admin_auth)])
def delete_dataset(name: str) -> JSONResponse:
    """Delete a dataset, its version/raw tables, metadata, and Knowledge Graph nodes."""
    dp = app.state.datapilot
    try:
        result = dp.duckdb_tool.delete_dataset(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Failed to delete dataset '%s': %s", name, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete dataset: {redact_sensitive_error(str(exc))}",
        ) from exc

    try:
        dp.neo4j_tool.delete_table_graph(name)
    except Exception as exc:
        LOGGER.warning("Neo4j delete_table_graph failed for '%s': %s", name, exc)

    try:
        dp.event_bus.publish(
            ActivityEvent(
                event_type="dataset_deleted",
                title="Dataset deleted",
                message=f"Deleted dataset '{name}' and associated metadata.",
                table_name=name,
                severity="info",
                metadata={"dropped_tables": result.get("dropped_tables", [])},
            )
        )
    except Exception as ev_exc:
        LOGGER.debug("Event emission failed on DELETE /datasets/%s: %s", name, ev_exc)

    return JSONResponse(content=result)


@app.post("/reset", dependencies=[Depends(require_admin_auth)])
def reset() -> dict[str, str]:
    """Clear all user tables from DuckDB and reset database and knowledge graph state."""
    app.state.datapilot.duckdb_tool.reset_database()
    app.state.datapilot.neo4j_tool.reset_knowledge_graph()
    return {"message": "Database and active tables successfully reset."}


# ------------------------------------------------------------------
# Persistent Analysis History Endpoints
# ------------------------------------------------------------------

@app.post("/history", status_code=201)
def create_analysis_history(record: AnalysisHistoryCreate) -> JSONResponse:
    """Create a persistent analysis history record."""
    payload = record.model_dump() if hasattr(record, "model_dump") else record.dict()
    saved = app.state.datapilot.duckdb_tool.save_analysis_history(payload)
    return JSONResponse(
        status_code=201,
        content=jsonable_encoder(saved, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}),
    )


@app.get("/history")
def list_analysis_history(
    limit: int = 50,
    offset: int = 0,
    table_name: str | None = None,
    q: str | None = None,
) -> JSONResponse:
    """List persisted analysis history records."""
    items = app.state.datapilot.duckdb_tool.list_analysis_history(
        limit=limit, offset=offset, table_name=table_name, search=q
    )
    return JSONResponse(
        content=jsonable_encoder(items, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@app.get("/history/search")
def search_analysis_history(
    q: str = "",
    table_name: str | None = None,
    limit: int = 50,
) -> JSONResponse:
    """Search persisted analysis history by question, SQL, answer, or table name."""
    items = app.state.datapilot.duckdb_tool.list_analysis_history(
        limit=limit, offset=0, table_name=table_name, search=q
    )
    return JSONResponse(
        content=jsonable_encoder(items, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@app.get("/history/{analysis_id}")
def get_analysis_history_item(analysis_id: str) -> JSONResponse:
    """Retrieve a single analysis history record by ID."""
    item = app.state.datapilot.duckdb_tool.get_analysis_history(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' was not found.")
    return JSONResponse(
        content=jsonable_encoder(item, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@app.delete("/history/{analysis_id}", dependencies=[Depends(require_admin_auth)])
def delete_analysis_history_item(analysis_id: str) -> dict[str, str]:
    """Delete an analysis history record by ID."""
    deleted = app.state.datapilot.duckdb_tool.delete_analysis_history(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' was not found.")
    return {"message": f"Analysis '{analysis_id}' deleted."}


@app.get("/datasets/{name}/versions")
def list_dataset_versions_endpoint(name: str) -> JSONResponse:
    """List all persisted versions for a dataset."""
    from app.services.versioning import list_dataset_versions

    versions = list_dataset_versions(app.state.datapilot.duckdb_tool, name)
    if not versions:
        raise HTTPException(status_code=404, detail=f"No versions found for dataset '{name}'.")
    return JSONResponse(content=jsonable_encoder(versions))


@app.get("/datasets/{name}/compare")
def compare_dataset_versions_endpoint(
    name: str,
    from_version: int | None = None,
    to_version: int | None = None,
) -> JSONResponse:
    """Compare two versions of a dataset (schema, types, key-based records, KPIs, quality)."""
    from app.services.versioning import compare_dataset_versions

    try:
        report = compare_dataset_versions(
            app.state.datapilot.duckdb_tool,
            name,
            from_version=from_version,
            to_version=to_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(content=jsonable_encoder(report))


@app.get("/datasets/{name}/comparisons")
def list_dataset_comparisons_endpoint(name: str, limit: int = 20) -> JSONResponse:
    """List historical version comparison reports for a dataset."""
    from app.services.versioning import list_version_comparisons

    items = list_version_comparisons(app.state.datapilot.duckdb_tool, name, limit=limit)
    return JSONResponse(content=jsonable_encoder(items))


@app.get("/health")
def health() -> JSONResponse:
    """Deep health check verifying DuckDB connectivity and storage accessibility."""
    checks: dict[str, str] = {}
    healthy = True
    try:
        tool = app.state.datapilot.duckdb_tool
        with duckdb.connect(tool.database_path) as conn:
            conn.execute("SELECT 1").fetchone()
        checks["duckdb"] = "ok"
    except Exception as exc:
        LOGGER.warning("Health check DuckDB failure: %s", exc)
        checks["duckdb"] = f"error: {redact_sensitive_error(str(exc))}"
        healthy = False

    try:
        UPLOAD_JOB_DIR.mkdir(parents=True, exist_ok=True)
        checks["storage"] = "ok"
    except Exception as exc:
        LOGGER.warning("Health check storage failure: %s", exc)
        checks["storage"] = f"error: {redact_sensitive_error(str(exc))}"
        healthy = False

    SYSTEM_HEALTH_GAUGE.set(1 if healthy else 0)
    status_str = "healthy" if healthy else "degraded"
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": status_str, "checks": checks},
    )


@app.post("/ml/analyze")
def ml_analyze(request: MLAnalyzeRequest) -> JSONResponse:
    """Run anomaly detection, forecasting, segmentation, churn prediction, or root cause analysis."""
    tool = app.state.datapilot.duckdb_tool
    table_cols = tool.get_table_columns_map(force_refresh=True)
    if request.table_name not in table_cols:
        raise HTTPException(status_code=404, detail=f"Table '{request.table_name}' not found.")

    with duckdb.connect(tool.database_path) as conn:
        df = conn.execute(f'SELECT * FROM "{request.table_name}" LIMIT 50000').fetchdf()

    task = request.task.lower().strip()
    if task == "anomaly":
        from app.ml.anomaly_detector import AnomalyDetector
        out = AnomalyDetector().detect(df)
    elif task == "forecast":
        from app.ml.forecaster import TimeSeriesForecaster
        if not request.date_col or not request.value_col:
            raise HTTPException(status_code=422, detail="date_col and value_col are required for forecasting.")
        out = TimeSeriesForecaster.forecast(df, date_col=request.date_col, value_col=request.value_col, horizon=request.horizon)
    elif task == "segment":
        from app.ml.segmentation import CustomerSegmenter
        out = CustomerSegmenter.segment(df)
    elif task == "churn":
        from app.ml.churn_predictor import ChurnPredictor
        out = ChurnPredictor.predict(df, target_col=request.target_col)
    elif task == "root_cause":
        from app.ml.root_cause import RootCauseAnalyzer
        if not request.value_col:
            raise HTTPException(status_code=422, detail="value_col is required for root_cause analysis.")
        out = RootCauseAnalyzer.analyze(df, metric_col=request.value_col, date_col=request.date_col)
    else:
        raise HTTPException(status_code=422, detail=f"Unsupported ML task '{request.task}'.")

    return JSONResponse(content=jsonable_encoder(out, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}))


# ------------------------------------------------------------------
# Real-Time Monitoring, Dataset Append & WebSocket Events
# ------------------------------------------------------------------

class ThresholdRuleRequest(BaseModel):
    """KPI threshold rule for real-time monitoring."""

    table_name: str
    metric: str
    operator: str = ">"
    threshold: float


class AppendRecordsRequest(BaseModel):
    """Payload to append new records to an existing DuckDB table."""

    records: list[dict[str, Any]]


@app.post("/datasets/{name}/records")
def append_dataset_records(name: str, request: AppendRecordsRequest) -> JSONResponse:
    """Append records to an existing user table and trigger change-monitor events."""
    tool = app.state.datapilot.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Table '{name}' not found.")
    if not request.records:
        raise HTTPException(status_code=422, detail="records must not be empty.")

    table_cols = tool.get_table_columns_map(force_refresh=True).get(name, [])
    if not table_cols:
        raise HTTPException(status_code=404, detail=f"Schema for table '{name}' not found.")

    new_df = pd.DataFrame(request.records)
    incoming_cols = set(new_df.columns)
    expected_cols = set(table_cols)
    unknown_cols = sorted(incoming_cols - expected_cols)
    missing_cols = sorted(expected_cols - incoming_cols)
    if unknown_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown column(s) for table '{name}': {', '.join(unknown_cols)}.",
        )
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required column(s) for table '{name}': {', '.join(missing_cols)}.",
        )

    new_df = new_df[table_cols]
    try:
        with tool._lock:
            with tool._connect() as conn:
                conn.register("_append_df", new_df)
                conn.execute(f'INSERT INTO "{name}" SELECT * FROM _append_df')
    except Exception as exc:
        LOGGER.warning("Failed to append records to '%s': %s", name, exc)
        raise HTTPException(status_code=422, detail=f"Failed to append records to '{name}': {redact_sensitive_error(str(exc))}") from exc

    tool._invalidate_caches()
    emitted = app.state.datapilot.change_monitor.check_for_changes(tool, app.state.datapilot.event_bus)
    return JSONResponse(
        content=jsonable_encoder(
            {
                "table_name": name,
                "appended_rows": len(new_df),
                "events_emitted": [e.model_dump() for e in emitted],
            }
        )
    )


@app.get("/events")
def list_activity_events(
    limit: int = 50,
    event_type: str | None = None,
    table_name: str | None = None,
) -> JSONResponse:
    """List persisted real-time activity events."""
    events = app.state.datapilot.event_bus.list_events(
        limit=limit, event_type=event_type, table_name=table_name
    )
    return JSONResponse(content=jsonable_encoder(events))


@app.post("/events/check-updates")
def check_dataset_updates() -> JSONResponse:
    """Trigger a controlled DuckDB poll for dataset changes and KPI threshold breaches."""
    dp = app.state.datapilot
    emitted = dp.change_monitor.check_for_changes(dp.duckdb_tool, dp.event_bus)
    return JSONResponse(content={"events_emitted": [e.model_dump() for e in emitted]})


@app.post("/events/thresholds", status_code=201)
def register_kpi_threshold(rule: ThresholdRuleRequest) -> JSONResponse:
    """Register a KPI threshold rule for real-time monitoring."""
    dp = app.state.datapilot
    saved = dp.change_monitor.add_threshold(rule.model_dump() if hasattr(rule, "model_dump") else rule.dict())
    dp.change_monitor.check_for_changes(dp.duckdb_tool, dp.event_bus)
    return JSONResponse(status_code=201, content=saved)


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket) -> None:
    """Stream real-time activity events over WebSocket with initial snapshot and keepalive."""
    token = (
        _extract_token(
            websocket.headers.get("x-api-key"),
            websocket.headers.get("authorization"),
        )
        or websocket.query_params.get("api_key")
        or websocket.query_params.get("token")
    )
    if not _is_valid_api_token(token):
        await websocket.close(code=1008, reason="Invalid or missing API key.")
        return

    bus = app.state.datapilot.event_bus
    await bus.ws_manager.connect(websocket)
    try:
        snapshot = bus.list_events(limit=20)
        await websocket.send_json({"type": "snapshot", "events": snapshot})
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        bus.ws_manager.disconnect(websocket)
    except Exception:
        bus.ws_manager.disconnect(websocket)


# ------------------------------------------------------------------
# Autonomous Monitoring, Investigations & Scheduled Reports
# ------------------------------------------------------------------

class KPIMonitorRequest(BaseModel):
    """Request body to create a KPI monitor rule."""

    table_name: str
    metric: str
    operator: str = ">"
    threshold: float | None = None
    pct_change_threshold: float | None = None
    date_col: str | None = None
    enabled: bool = True


class ScheduledReportRequest(BaseModel):
    """Request body to create a daily, weekly, or monthly scheduled report."""

    table_name: str
    frequency: str = "daily"
    date_col: str | None = None
    value_col: str | None = None
    recipient: str = ""
    enabled: bool = True
    next_run_at: str | None = None


@app.post("/automation/monitors", status_code=201)
def create_kpi_monitor(request: KPIMonitorRequest) -> JSONResponse:
    """Create a persistent KPI monitor rule."""
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    saved = app.state.datapilot.automation.create_monitor(payload)
    return JSONResponse(status_code=201, content=saved)


@app.get("/automation/monitors")
def list_kpi_monitors() -> JSONResponse:
    """List configured KPI monitor rules."""
    return JSONResponse(content=app.state.datapilot.automation.list_monitors())


@app.post("/automation/monitors/evaluate")
def evaluate_kpi_monitors() -> JSONResponse:
    """Evaluate all enabled KPI monitors and run autonomous investigations on breaches/anomalies."""
    dp = app.state.datapilot
    investigations = dp.automation.evaluate_monitors(dp.duckdb_tool, publisher=dp.event_bus)
    return JSONResponse(content=jsonable_encoder({"triggered": len(investigations), "investigations": investigations}))


@app.get("/automation/investigations")
def list_investigations(limit: int = 50) -> JSONResponse:
    """List autonomous investigation reports."""
    return JSONResponse(content=jsonable_encoder(app.state.datapilot.automation.list_investigations(limit=limit)))


@app.post("/automation/schedules", status_code=201)
def create_report_schedule(request: ScheduledReportRequest) -> JSONResponse:
    """Create a persistent daily, weekly, or monthly report schedule."""
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    try:
        saved = app.state.datapilot.automation.create_schedule(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(status_code=201, content=saved)


@app.get("/automation/schedules")
def list_report_schedules() -> JSONResponse:
    """List configured report schedules."""
    return JSONResponse(content=app.state.datapilot.automation.list_schedules())


@app.post("/automation/schedules/{schedule_id}/run")
def run_report_schedule_now(schedule_id: str) -> JSONResponse:
    """Execute a scheduled report immediately."""
    dp = app.state.datapilot
    try:
        res = dp.automation.execute_schedule(schedule_id, dp.duckdb_tool, publisher=dp.event_bus)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(content=jsonable_encoder(res))


@app.get("/automation/schedules/runs")
def list_schedule_runs(schedule_id: str | None = None, limit: int = 50) -> JSONResponse:
    """List scheduled report execution history."""
    return JSONResponse(content=jsonable_encoder(app.state.datapilot.automation.list_schedule_runs(schedule_id=schedule_id, limit=limit)))


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
