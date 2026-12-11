"""Real-time activity event model, publisher abstraction, DuckDB persistence, WebSocket broadcast, and DuckDB polling monitor."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import threading
import uuid
from abc import ABC, abstractmethod
from typing import Any

import duckdb
from fastapi import WebSocket
from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)

VALID_EVENT_TYPES = {
    "dataset_uploaded",
    "new_data_ingested",
    "dataset_updated",
    "analysis_completed",
    "anomaly_detected",
    "kpi_threshold_breached",
    "automated_report_generated",
}


class ActivityEvent(BaseModel):
    """Normalized activity event schema."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    event_type: str
    title: str
    message: str
    table_name: str | None = None
    severity: str = "info"  # "info" | "warning" | "critical"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EventPublisher(ABC):
    """Abstract event publisher enabling future external broker/database backends."""

    @abstractmethod
    def publish(self, event: ActivityEvent) -> ActivityEvent:
        """Persist and broadcast an activity event."""


class WebSocketConnectionManager:
    """Manages active WebSocket subscribers with safe disconnect cleanup."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        with self._lock:
            self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        with self._lock:
            self._connections.discard(websocket)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._connections)

    async def broadcast_async(self, payload: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._connections)
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            with self._lock:
                for ws in dead:
                    self._connections.discard(ws)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        """Broadcast from either an async context or a sync background thread."""
        try:
            running_loop = asyncio.get_running_loop()
            running_loop.create_task(self.broadcast_async(payload))
            return
        except RuntimeError:
            pass

        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_async(payload), self._loop)


class LocalEventBus(EventPublisher):
    """DuckDB-backed event persistence + WebSocket broadcaster."""

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        self.ws_manager = WebSocketConnectionManager()
        self._db_lock = threading.Lock()
        self._ensure_table()

    def _ensure_table(self) -> None:
        with self._db_lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS _activity_events (
                        event_id VARCHAR PRIMARY KEY,
                        event_type VARCHAR,
                        title VARCHAR,
                        message VARCHAR,
                        table_name VARCHAR,
                        severity VARCHAR,
                        metadata JSON,
                        created_at VARCHAR
                    )
                """)

    def publish(self, event: ActivityEvent) -> ActivityEvent:
        """Persist event to DuckDB and broadcast to WebSocket subscribers."""
        self._ensure_table()
        with self._db_lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO _activity_events (
                        event_id, event_type, title, message, table_name, severity, metadata, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?::JSON, ?)
                    """,
                    [
                        event.event_id,
                        event.event_type,
                        event.title,
                        event.message,
                        event.table_name,
                        event.severity,
                        json.dumps(event.metadata, default=str),
                        event.created_at,
                    ],
                )
        self.ws_manager.broadcast_threadsafe({"type": "event", "event": event.model_dump()})
        return event

    def list_events(
        self,
        limit: int = 50,
        event_type: str | None = None,
        table_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query persisted activity events ordered newest-first."""
        self._ensure_table()
        query = (
            "SELECT event_id, event_type, title, message, table_name, severity, metadata, created_at "
            "FROM _activity_events WHERE 1=1"
        )
        params: list[Any] = []
        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        if table_name:
            query += " AND table_name = ?"
            params.append(table_name)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))

        with self._db_lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                rows = conn.execute(query, params).fetchall()

        cols = ["event_id", "event_type", "title", "message", "table_name", "severity", "metadata", "created_at"]
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(zip(cols, r))
            if isinstance(item.get("metadata"), str):
                try:
                    item["metadata"] = json.loads(item["metadata"])
                except Exception:
                    item["metadata"] = {}
            elif item.get("metadata") is None:
                item["metadata"] = {}
            results.append(item)
        return results


class DatasetChangeMonitor:
    """Controlled DuckDB polling monitor that emits events when tables or row counts change."""

    def __init__(self) -> None:
        self._snapshots: dict[str, int] = {}
        self._thresholds: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add_threshold(self, rule: dict[str, Any]) -> dict[str, Any]:
        """Register a KPI threshold rule: {table_name, metric, operator, threshold}."""
        with self._lock:
            self._thresholds.append(rule)
        return rule

    def list_thresholds(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._thresholds)

    def seed_snapshot(self, duckdb_tool: Any) -> None:
        """Initialize baseline row counts without emitting spurious startup events."""
        try:
            counts = duckdb_tool.get_table_row_counts()
            with self._lock:
                self._snapshots = dict(counts)
        except Exception as exc:
            LOGGER.debug("Could not seed DatasetChangeMonitor snapshot: %s", exc)

    def check_for_changes(self, duckdb_tool: Any, publisher: EventPublisher) -> list[ActivityEvent]:
        """Poll DuckDB table row counts and evaluate KPI thresholds, emitting events on changes."""
        emitted: list[ActivityEvent] = []
        try:
            current_counts = duckdb_tool.get_table_row_counts()
        except Exception as exc:
            LOGGER.debug("Monitor poll failed: %s", exc)
            return emitted

        with self._lock:
            prev_counts = dict(self._snapshots)
            self._snapshots = dict(current_counts)
            rules = list(self._thresholds)

        for tbl, new_cnt in current_counts.items():
            old_cnt = prev_counts.get(tbl)
            if old_cnt is None:
                ev = publisher.publish(ActivityEvent(
                    event_type="new_data_ingested",
                    title=f"New dataset '{tbl}' ingested",
                    message=f"Table '{tbl}' appeared with {new_cnt:,} records.",
                    table_name=tbl,
                    severity="info",
                    metadata={"rows": new_cnt},
                ))
                emitted.append(ev)
            elif new_cnt != old_cnt:
                delta = new_cnt - old_cnt
                ev = publisher.publish(ActivityEvent(
                    event_type="new_data_ingested" if delta > 0 else "dataset_updated",
                    title=f"Dataset '{tbl}' updated",
                    message=f"Row count changed from {old_cnt:,} to {new_cnt:,} ({delta:+,}).",
                    table_name=tbl,
                    severity="info",
                    metadata={"previous_rows": old_cnt, "current_rows": new_cnt, "delta": delta},
                ))
                emitted.append(ev)

        # Evaluate registered KPI threshold rules
        for rule in rules:
            tbl = rule.get("table_name")
            metric = rule.get("metric")
            op = rule.get("operator", ">")
            threshold = float(rule.get("threshold", 0))
            if not tbl or tbl not in current_counts or not metric:
                continue
            try:
                rows = duckdb_tool.execute_read_only(
                    f'SELECT MAX("{metric}") AS max_val, MIN("{metric}") AS min_val, AVG("{metric}") AS avg_val FROM "{tbl}"'
                )
                if not rows:
                    continue
                val = rows[0].get("max_val") if op in (">", ">=") else rows[0].get("min_val")
                if val is None:
                    continue
                val_f = float(val)
                breached = (
                    (op == ">" and val_f > threshold)
                    or (op == ">=" and val_f >= threshold)
                    or (op == "<" and val_f < threshold)
                    or (op == "<=" and val_f <= threshold)
                )
                if breached:
                    ev = publisher.publish(ActivityEvent(
                        event_type="kpi_threshold_breached",
                        title=f"KPI threshold breached on '{tbl}.{metric}'",
                        message=f"Observed {metric}={val_f:,.2f} breached rule ({op} {threshold:,.2f}).",
                        table_name=tbl,
                        severity="warning",
                        metadata={"metric": metric, "observed": val_f, "operator": op, "threshold": threshold},
                    ))
                    emitted.append(ev)
            except Exception as exc:
                LOGGER.debug("Threshold check failed for %s.%s: %s", tbl, metric, exc)

        return emitted
