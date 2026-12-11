"""FastAPI entrypoint exposing uploads, queries, metrics, and pipeline wiring."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import duckdb
import openpyxl  # noqa: F401
import pandas as pd
import pyarrow  # noqa: F401
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.graph import END, START, StateGraph
from prometheus_client import Counter, Gauge, Histogram

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.agents.state import PipelineState
from app.api.auth import (
    _extract_token,
    _is_valid_api_token,
    require_admin_auth,
    require_api_auth,
    validate_deployment_security,
)
from app.api.routers import automation, datasets, health, ml, query, relationships
from app.api.routers.automation import KPIMonitorRequest, ScheduledReportRequest, ThresholdRuleRequest
from app.api.routers.datasets import AppendRecordsRequest
from app.api.routers.ml import MLAnalyzeRequest
from app.api.routers.query import AnalysisHistoryCreate, DrilldownRequest, QueryRequest, SQLQueryRequest
from app.api.routers.relationships import RelationshipModel
from app.mcp.duckdb_tool import DuckDBTool
from app.mcp.neo4j_tool import Neo4jTool
from app.services.agent_security import redact_sensitive_error
from app.services.automation import AutomationService
from app.services.events import ActivityEvent, DatasetChangeMonitor, LocalEventBus

LOGGER = logging.getLogger(__name__)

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


class DataPilotApp:
    """Application dependencies and compiled LangGraph pipeline."""

    def __init__(self) -> None:
        validate_deployment_security()
        model_req = os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = resolve_ollama_model(model_req, base_url)
        LOGGER.info("DataPilotApp initialized with model: %s (requested: %s)", model, model_req)

        duckdb_tool = DuckDBTool(os.getenv("DUCKDB_PATH", "./data/datapilot.duckdb"))
        neo4j_tool = Neo4jTool(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            os.getenv("NEO4J_USER", "neo4j"),
            os.getenv("NEO4J_PASSWORD", "datapilot"),
        )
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


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv(
        "DATAPILOT_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3001",
    )
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3001"]


app = FastAPI(title="DataPilot AI", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PUBLIC_HTTP_PATHS = {"/health", "/metrics", "/system/health"}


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
    """Enforce centralized API key auth (except public probes/CORS preflight) and record Prometheus metrics."""
    path = request.url.path
    if request.method != "OPTIONS" and path not in _PUBLIC_HTTP_PATHS:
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


# ------------------------------------------------------------------
# Upload / Ingestion Helpers (re-exported for backward compatibility)
# ------------------------------------------------------------------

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
        from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(duckdb_tool.database_path) as conn:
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

        from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(duckdb_tool.database_path) as conn:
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


# Mount all modular routers
app.include_router(health.router)
app.include_router(datasets.router)
app.include_router(query.router)
app.include_router(relationships.router)
app.include_router(ml.router)
app.include_router(automation.router)
