"""Real-time events, WebSocket streaming (short-lived ws_token), KPI monitors, and scheduled reports."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.auth import _extract_token, _is_valid_api_token, require_api_auth
from app.api.ws_tokens import DEFAULT_WS_TOKEN_TTL_SECONDS, consume_ws_token, issue_ws_token

router = APIRouter()


class ThresholdRuleRequest(BaseModel):
    """KPI threshold rule for real-time monitoring."""

    table_name: str
    metric: str
    operator: str = ">"
    threshold: float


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


@router.post("/ws-token", dependencies=[Depends(require_api_auth)])
def create_ws_token() -> JSONResponse:
    """Issue a short-lived (60s TTL), single-use WebSocket session token."""
    token = issue_ws_token(ttl_seconds=DEFAULT_WS_TOKEN_TTL_SECONDS)
    return JSONResponse(
        content={"ws_token": token, "expires_in": int(DEFAULT_WS_TOKEN_TTL_SECONDS)}
    )


@router.get("/events")
def list_activity_events(
    request: Request,
    limit: int = 50,
    event_type: str | None = None,
    table_name: str | None = None,
) -> JSONResponse:
    """List persisted real-time activity events."""
    events = request.app.state.datapilot.event_bus.list_events(
        limit=limit, event_type=event_type, table_name=table_name
    )
    return JSONResponse(content=jsonable_encoder(events))


@router.post("/events/check-updates")
def check_dataset_updates(request: Request) -> JSONResponse:
    """Trigger a controlled DuckDB poll for dataset changes and KPI threshold breaches."""
    dp = request.app.state.datapilot
    emitted = dp.change_monitor.check_for_changes(dp.duckdb_tool, dp.event_bus)
    return JSONResponse(content={"events_emitted": [e.model_dump() for e in emitted]})


@router.post("/events/thresholds", status_code=201)
def register_kpi_threshold(rule: ThresholdRuleRequest, request: Request) -> JSONResponse:
    """Register a KPI threshold rule for real-time monitoring."""
    dp = request.app.state.datapilot
    saved = dp.change_monitor.add_threshold(rule.model_dump() if hasattr(rule, "model_dump") else rule.dict())
    dp.change_monitor.check_for_changes(dp.duckdb_tool, dp.event_bus)
    return JSONResponse(status_code=201, content=saved)


@router.websocket("/ws/events")
async def websocket_events(websocket: WebSocket) -> None:
    """Stream real-time activity events over WebSocket with short-lived ws_token or API key auth."""
    ws_token = websocket.query_params.get("ws_token")
    if ws_token is not None:
        if not consume_ws_token(ws_token):
            await websocket.close(code=1008, reason="Invalid or expired WebSocket token.")
            return
    else:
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

    bus = websocket.app.state.datapilot.event_bus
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


@router.post("/automation/monitors", status_code=201)
def create_kpi_monitor(body: KPIMonitorRequest, request: Request) -> JSONResponse:
    """Create a persistent KPI monitor rule."""
    payload = body.model_dump() if hasattr(body, "model_dump") else body.dict()
    saved = request.app.state.datapilot.automation.create_monitor(payload)
    return JSONResponse(status_code=201, content=saved)


@router.get("/automation/monitors")
def list_kpi_monitors(request: Request) -> JSONResponse:
    """List configured KPI monitor rules."""
    return JSONResponse(content=request.app.state.datapilot.automation.list_monitors())


@router.post("/automation/monitors/evaluate")
def evaluate_kpi_monitors(request: Request) -> JSONResponse:
    """Evaluate all enabled KPI monitors and run autonomous investigations on breaches/anomalies."""
    dp = request.app.state.datapilot
    investigations = dp.automation.evaluate_monitors(dp.duckdb_tool, publisher=dp.event_bus)
    return JSONResponse(content=jsonable_encoder({"triggered": len(investigations), "investigations": investigations}))


@router.get("/automation/investigations")
def list_investigations(request: Request, limit: int = 50) -> JSONResponse:
    """List autonomous investigation reports."""
    return JSONResponse(content=jsonable_encoder(request.app.state.datapilot.automation.list_investigations(limit=limit)))


@router.post("/automation/schedules", status_code=201)
def create_report_schedule(body: ScheduledReportRequest, request: Request) -> JSONResponse:
    """Create a persistent daily, weekly, or monthly report schedule."""
    payload = body.model_dump() if hasattr(body, "model_dump") else body.dict()
    try:
        saved = request.app.state.datapilot.automation.create_schedule(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(status_code=201, content=saved)


@router.get("/automation/schedules")
def list_report_schedules(request: Request) -> JSONResponse:
    """List configured report schedules."""
    return JSONResponse(content=request.app.state.datapilot.automation.list_schedules())


@router.post("/automation/schedules/{schedule_id}/run")
def run_report_schedule_now(schedule_id: str, request: Request) -> JSONResponse:
    """Execute a scheduled report immediately."""
    dp = request.app.state.datapilot
    try:
        res = dp.automation.execute_schedule(schedule_id, dp.duckdb_tool, publisher=dp.event_bus)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(content=jsonable_encoder(res))


@router.get("/automation/schedules/runs")
def list_schedule_runs(request: Request, schedule_id: str | None = None, limit: int = 50) -> JSONResponse:
    """List scheduled report execution history."""
    return JSONResponse(
        content=jsonable_encoder(
            request.app.state.datapilot.automation.list_schedule_runs(schedule_id=schedule_id, limit=limit)
        )
    )
