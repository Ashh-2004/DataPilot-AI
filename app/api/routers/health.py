"""Health and Prometheus metrics endpoints."""

from __future__ import annotations

import duckdb
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.services.agent_security import redact_sensitive_error

router = APIRouter()


@router.get("/health")
def health(request: Request) -> JSONResponse:
    """Deep health check verifying DuckDB connectivity and storage accessibility."""
    import app.api.main as main_mod

    checks: dict[str, str] = {}
    healthy = True
    try:
        tool = request.app.state.datapilot.duckdb_tool
        with tool._lock:
            with tool._connect_read_only() as conn:
                conn.execute("SELECT 1").fetchone()
        checks["duckdb"] = "ok"
    except Exception as exc:
        main_mod.LOGGER.warning("Health check DuckDB failure: %s", exc)
        checks["duckdb"] = f"error: {redact_sensitive_error(str(exc))}"
        healthy = False

    try:
        main_mod.UPLOAD_JOB_DIR.mkdir(parents=True, exist_ok=True)
        checks["storage"] = "ok"
    except Exception as exc:
        main_mod.LOGGER.warning("Health check storage failure: %s", exc)
        checks["storage"] = f"error: {redact_sensitive_error(str(exc))}"
        healthy = False

    main_mod.SYSTEM_HEALTH_GAUGE.set(1 if healthy else 0)
    status_str = "healthy" if healthy else "degraded"
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": status_str, "checks": checks},
    )


@router.get("/system/health")
def system_health(request: Request) -> JSONResponse:
    """Alias for /health exposing system health status."""
    return health(request)


@router.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
