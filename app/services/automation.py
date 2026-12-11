"""Autonomous KPI monitoring, root-cause investigation, executive summary generation, and scheduled reports."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
import threading
import uuid
from typing import Any
from urllib.parse import urlparse

import duckdb
import pandas as pd

from app.ml.alert_router import AlertRouter
from app.ml.anomaly_detector import AnomalyDetector
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.root_cause import RootCauseAnalyzer
from app.services.events import ActivityEvent, EventPublisher

LOGGER = logging.getLogger(__name__)


def _next_run_iso(frequency: str, from_dt: datetime | None = None) -> str:
    now = from_dt or datetime.now(timezone.utc)
    freq = frequency.lower().strip()
    if freq == "daily":
        nxt = now + timedelta(days=1)
    elif freq == "weekly":
        nxt = now + timedelta(weeks=1)
    elif freq == "monthly":
        nxt = now + timedelta(days=30)
    else:
        nxt = now + timedelta(days=1)
    return nxt.isoformat()


class AutomationService:
    """Manages persistent KPI monitors, autonomous investigations, executive summaries, and scheduled reports."""

    def __init__(self, database_path: str, alert_router: AlertRouter | None = None) -> None:
        self.database_path = database_path
        self.alert_router = alert_router or AlertRouter()
        self._lock = threading.Lock()
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS _kpi_monitors (
                        rule_id VARCHAR PRIMARY KEY,
                        table_name VARCHAR,
                        metric VARCHAR,
                        operator VARCHAR,
                        threshold DOUBLE,
                        pct_change_threshold DOUBLE,
                        date_col VARCHAR,
                        enabled BOOLEAN DEFAULT TRUE,
                        created_at VARCHAR
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS _investigation_reports (
                        investigation_id VARCHAR PRIMARY KEY,
                        table_name VARCHAR,
                        metric VARCHAR,
                        trigger_reason VARCHAR,
                        severity VARCHAR,
                        executive_summary VARCHAR,
                        report JSON,
                        notification_status JSON,
                        created_at VARCHAR
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS _scheduled_reports (
                        schedule_id VARCHAR PRIMARY KEY,
                        table_name VARCHAR,
                        frequency VARCHAR,
                        date_col VARCHAR,
                        value_col VARCHAR,
                        recipient VARCHAR,
                        enabled BOOLEAN DEFAULT TRUE,
                        next_run_at VARCHAR,
                        last_run_at VARCHAR,
                        created_at VARCHAR
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS _scheduled_report_runs (
                        run_id VARCHAR PRIMARY KEY,
                        schedule_id VARCHAR,
                        table_name VARCHAR,
                        status VARCHAR,
                        executive_summary VARCHAR,
                        report JSON,
                        notification_status JSON,
                        error VARCHAR,
                        executed_at VARCHAR
                    )
                """)

    # ------------------------------------------------------------------
    # KPI Monitors
    # ------------------------------------------------------------------

    def create_monitor(self, rule: dict[str, Any]) -> dict[str, Any]:
        self._ensure_tables()
        rule_id = str(rule.get("rule_id") or uuid.uuid4().hex)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO _kpi_monitors (
                        rule_id, table_name, metric, operator, threshold, pct_change_threshold, date_col, enabled, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        rule_id,
                        rule["table_name"],
                        rule["metric"],
                        rule.get("operator", ">"),
                        rule.get("threshold"),
                        rule.get("pct_change_threshold"),
                        rule.get("date_col"),
                        bool(rule.get("enabled", True)),
                        now,
                    ],
                )
        return {
            "rule_id": rule_id,
            "table_name": rule["table_name"],
            "metric": rule["metric"],
            "operator": rule.get("operator", ">"),
            "threshold": rule.get("threshold"),
            "pct_change_threshold": rule.get("pct_change_threshold"),
            "date_col": rule.get("date_col"),
            "enabled": bool(rule.get("enabled", True)),
            "created_at": now,
        }

    def list_monitors(self) -> list[dict[str, Any]]:
        self._ensure_tables()
        cols = ["rule_id", "table_name", "metric", "operator", "threshold", "pct_change_threshold", "date_col", "enabled", "created_at"]
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                rows = conn.execute(f"SELECT {', '.join(cols)} FROM _kpi_monitors ORDER BY created_at DESC").fetchall()
        return [dict(zip(cols, r)) for r in rows]

    # ------------------------------------------------------------------
    # Executive Summary & Autonomous Investigation
    # ------------------------------------------------------------------

    def generate_executive_summary(
        self,
        df: pd.DataFrame,
        table_name: str,
        metric_col: str | None = None,
        date_col: str | None = None,
    ) -> dict[str, Any]:
        """Generate an evidence-grounded business executive summary from real table data."""
        num_cols = list(df.select_dtypes(include="number").columns)
        non_id_nums = [c for c in num_cols if not str(c).lower().endswith("_id") and str(c).lower() != "id"]
        target_metric = metric_col if (metric_col and metric_col in df.columns) else (non_id_nums[0] if non_id_nums else None)

        perf: dict[str, Any] = {"total_records": int(len(df))}
        if target_metric:
            s = pd.to_numeric(df[target_metric], errors="coerce").dropna()
            if not s.empty:
                perf.update({
                    "metric": target_metric,
                    "total": round(float(s.sum()), 2),
                    "mean": round(float(s.mean()), 2),
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                })

        anomaly_res = AnomalyDetector().detect(df)
        rca_res = (
            RootCauseAnalyzer.analyze(df, metric_col=target_metric, date_col=date_col)
            if target_metric
            else {"status": "skipped", "reason": "No numeric metric available."}
        )
        forecast_res = (
            TimeSeriesForecaster.forecast(df, date_col=date_col, value_col=target_metric, horizon=3)
            if (date_col and target_metric)
            else {"status": "skipped", "reason": "No date_col specified."}
        )

        lines: list[str] = [f"Executive Summary for `{table_name}` ({len(df):,} records):"]
        if "total" in perf:
            lines.append(
                f"- **Performance (`{target_metric}`)**: Total={perf['total']:,.2f}, Average={perf['mean']:,.2f}, Range=[{perf['min']:,.2f}..{perf['max']:,.2f}]."
            )
        if rca_res.get("status") == "completed":
            lines.append(f"- **KPI Change & Contributors**: {rca_res['explanation']}")
        if anomaly_res.get("has_anomaly"):
            lines.append(
                f"- **Anomalies Detected**: {anomaly_res['anomaly_count']} anomalous row(s) flagged via {anomaly_res.get('method')} (severity={anomaly_res.get('severity')})."
            )
        else:
            lines.append("- **Anomalies Detected**: None.")
        if forecast_res.get("status") == "completed" and forecast_res.get("forecast"):
            nxt = forecast_res["forecast"][0]
            lines.append(
                f"- **Forecast Highlight**: Next-period projection for `{target_metric}` is {nxt['forecast']:,.2f} "
                f"(MAE={forecast_res['model_performance']['mae']})."
            )

        recommendations: list[str] = []
        if rca_res.get("top_contributors"):
            top_c = rca_res["top_contributors"][0]
            recommendations.append(
                f"Review `{top_c['dimension']}={top_c['category']}` which contributed {top_c['contribution_pct']:.1f}% of the observed `{target_metric}` shift."
            )
        if anomaly_res.get("has_anomaly"):
            recommendations.append(f"Audit the {anomaly_res['anomaly_count']} anomalous record(s) on `{anomaly_res.get('affected_metric') or target_metric}`.")
        if not recommendations:
            recommendations.append("Continue scheduled monitoring of primary KPIs.")

        return {
            "table_name": table_name,
            "performance": perf,
            "anomalies": {
                "has_anomaly": anomaly_res.get("has_anomaly", False),
                "anomaly_count": anomaly_res.get("anomaly_count", 0),
                "affected_metric": anomaly_res.get("affected_metric"),
                "severity": anomaly_res.get("severity", "low"),
            },
            "root_cause": rca_res,
            "forecast": forecast_res,
            "recommendations": recommendations,
            "summary_text": "\n".join(lines),
        }

    def run_investigation(
        self,
        duckdb_tool: Any,
        table_name: str,
        metric: str,
        trigger_reason: str,
        date_col: str | None = None,
        severity: str = "warning",
        publisher: EventPublisher | None = None,
        notify: bool = True,
    ) -> dict[str, Any]:
        """Run autonomous anomaly/KPI investigation, persist report, emit event, and notify n8n."""
        self._ensure_tables()
        with duckdb.connect(duckdb_tool.database_path) as conn:
            df = conn.execute(f'SELECT * FROM "{table_name}" LIMIT 50000').fetchdf()

        exec_summary = self.generate_executive_summary(df, table_name=table_name, metric_col=metric, date_col=date_col)
        inv_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()

        notification_status: dict[str, Any] = {"status": "skipped"}
        if notify:
            notif_type = "critical_kpi" if severity == "critical" else "anomaly_alert"
            notification_status = self.alert_router.send_payload(
                {
                    "investigation_id": inv_id,
                    "table_name": table_name,
                    "metric": metric,
                    "trigger_reason": trigger_reason,
                    "severity": severity,
                    "executive_summary": exec_summary["summary_text"],
                    "recommendations": exec_summary["recommendations"],
                    "anomalies": exec_summary["anomalies"],
                },
                notification_type=notif_type,
                dedup_key=f"inv:{table_name}:{metric}:{trigger_reason}",
            )

        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO _investigation_reports (
                        investigation_id, table_name, metric, trigger_reason, severity,
                        executive_summary, report, notification_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?::JSON, ?::JSON, ?)
                    """,
                    [
                        inv_id,
                        table_name,
                        metric,
                        trigger_reason,
                        severity,
                        exec_summary["summary_text"],
                        json.dumps(exec_summary, default=str),
                        json.dumps(notification_status, default=str),
                        now,
                    ],
                )

        if publisher is not None:
            publisher.publish(ActivityEvent(
                event_type="anomaly_detected",
                title=f"Autonomous investigation completed for '{table_name}.{metric}'",
                message=trigger_reason,
                table_name=table_name,
                severity=severity,
                metadata={"investigation_id": inv_id, "metric": metric},
            ))

        return {
            "investigation_id": inv_id,
            "table_name": table_name,
            "metric": metric,
            "trigger_reason": trigger_reason,
            "severity": severity,
            "executive_summary": exec_summary["summary_text"],
            "report": exec_summary,
            "notification_status": notification_status,
            "created_at": now,
        }

    def evaluate_monitors(self, duckdb_tool: Any, publisher: EventPublisher | None = None) -> list[dict[str, Any]]:
        """Evaluate all enabled KPI monitors (threshold, pct-change, anomaly) and run investigations on triggers."""
        monitors = [m for m in self.list_monitors() if m.get("enabled")]
        triggered_investigations: list[dict[str, Any]] = []
        user_tables = set(duckdb_tool.list_user_tables(force_refresh=True))

        for m in monitors:
            tbl = m["table_name"]
            metric = m["metric"]
            if tbl not in user_tables:
                continue
            with duckdb.connect(duckdb_tool.database_path) as conn:
                df = conn.execute(f'SELECT * FROM "{tbl}" LIMIT 50000').fetchdf()
            if df.empty or metric not in df.columns:
                continue

            s = pd.to_numeric(df[metric], errors="coerce").dropna()
            if s.empty:
                continue

            reasons: list[str] = []
            severity = "warning"
            op = m.get("operator", ">")
            thr = m.get("threshold")
            if thr is not None:
                obs = float(s.max()) if op in (">", ">=") else float(s.min())
                breached = (
                    (op == ">" and obs > thr)
                    or (op == ">=" and obs >= thr)
                    or (op == "<" and obs < thr)
                    or (op == "<=" and obs <= thr)
                )
                if breached:
                    reasons.append(f"Threshold breached: {metric}={obs:,.2f} ({op} {thr:,.2f})")
                    severity = "critical"

            pct_thr = m.get("pct_change_threshold")
            if pct_thr is not None:
                rca = RootCauseAnalyzer.analyze(df, metric_col=metric, date_col=m.get("date_col"))
                pct_val = rca.get("pct_change")
                if pct_val is not None and abs(float(pct_val)) >= float(pct_thr):
                    reasons.append(f"KPI percentage change {pct_val:+.1f}% exceeded ±{pct_thr}%")

            anom = AnomalyDetector().detect(df)
            if anom.get("has_anomaly") and anom.get("affected_metric") == metric:
                reasons.append(f"Detected {anom['anomaly_count']} anomaly(ies) on {metric}")

            if reasons:
                inv = self.run_investigation(
                    duckdb_tool=duckdb_tool,
                    table_name=tbl,
                    metric=metric,
                    trigger_reason="; ".join(reasons),
                    date_col=m.get("date_col"),
                    severity=severity,
                    publisher=publisher,
                    notify=True,
                )
                triggered_investigations.append(inv)

        return triggered_investigations

    def list_investigations(self, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_tables()
        cols = ["investigation_id", "table_name", "metric", "trigger_reason", "severity", "executive_summary", "report", "notification_status", "created_at"]
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                rows = conn.execute(
                    f"SELECT {', '.join(cols)} FROM _investigation_reports ORDER BY created_at DESC LIMIT ?",
                    [int(limit)],
                ).fetchall()
        out = []
        for r in rows:
            item = dict(zip(cols, r))
            for jf in ("report", "notification_status"):
                if isinstance(item.get(jf), str):
                    try:
                        item[jf] = json.loads(item[jf])
                    except Exception:
                        item[jf] = {}
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Scheduled Reports (daily / weekly / monthly)
    # ------------------------------------------------------------------

    def create_schedule(self, req: dict[str, Any]) -> dict[str, Any]:
        self._ensure_tables()
        freq = str(req.get("frequency", "daily")).lower().strip()
        if freq not in ("daily", "weekly", "monthly"):
            raise ValueError(f"Unsupported schedule frequency '{freq}'. Use daily, weekly, or monthly.")
        schedule_id = str(req.get("schedule_id") or uuid.uuid4().hex)
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        next_run = req.get("next_run_at") or _next_run_iso(freq, now_dt)

        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO _scheduled_reports (
                        schedule_id, table_name, frequency, date_col, value_col, recipient,
                        enabled, next_run_at, last_run_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    [
                        schedule_id,
                        req["table_name"],
                        freq,
                        req.get("date_col"),
                        req.get("value_col"),
                        req.get("recipient", ""),
                        bool(req.get("enabled", True)),
                        next_run,
                        now,
                    ],
                )
        return self.get_schedule(schedule_id) or {"schedule_id": schedule_id}

    def get_schedule(self, schedule_id: str) -> dict[str, Any] | None:
        self._ensure_tables()
        cols = ["schedule_id", "table_name", "frequency", "date_col", "value_col", "recipient", "enabled", "next_run_at", "last_run_at", "created_at"]
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                row = conn.execute(
                    f"SELECT {', '.join(cols)} FROM _scheduled_reports WHERE schedule_id = ?",
                    [schedule_id],
                ).fetchone()
        return dict(zip(cols, row)) if row else None

    def list_schedules(self) -> list[dict[str, Any]]:
        self._ensure_tables()
        cols = ["schedule_id", "table_name", "frequency", "date_col", "value_col", "recipient", "enabled", "next_run_at", "last_run_at", "created_at"]
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                rows = conn.execute(f"SELECT {', '.join(cols)} FROM _scheduled_reports ORDER BY created_at DESC").fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def _resolve_reports_webhook_url(self) -> tuple[str | None, str | None]:
        """Resolve and validate the dedicated reports webhook URL without falling back to the anomaly webhook."""
        raw = (
            os.getenv("N8N_REPORTS_WEBHOOK_URL", "").strip()
            or getattr(self.alert_router, "reports_webhook_url", "").strip()
        )
        if not raw:
            legacy = (getattr(self.alert_router, "webhook_url", "") or "").strip()
            if legacy and "datapilot-reports" in legacy.lower():
                raw = legacy
            else:
                return None, "N8N_REPORTS_WEBHOOK_URL not configured"

        parsed = urlparse(raw)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            return None, "N8N_REPORTS_WEBHOOK_URL is invalid"
        return raw, None

    def execute_schedule(
        self,
        schedule_id: str,
        duckdb_tool: Any,
        publisher: EventPublisher | None = None,
    ) -> dict[str, Any]:
        """Execute a scheduled report, deliver via n8n, persist run history, and advance next_run_at."""
        sched = self.get_schedule(schedule_id)
        if not sched:
            raise KeyError(f"Schedule '{schedule_id}' not found.")

        run_id = uuid.uuid4().hex
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        tbl = sched["table_name"]

        try:
            with duckdb.connect(duckdb_tool.database_path) as conn:
                df = conn.execute(f'SELECT * FROM "{tbl}" LIMIT 50000').fetchdf()
            summary = self.generate_executive_summary(
                df, table_name=tbl, metric_col=sched.get("value_col"), date_col=sched.get("date_col")
            )
            reports_url, url_err = self._resolve_reports_webhook_url()
            if url_err or not reports_url:
                notif = {"status": "skipped", "reason": url_err or "N8N_REPORTS_WEBHOOK_URL not configured", "attempts": 0}
            else:
                notif = self.alert_router.send_payload(
                    {
                        "schedule_id": schedule_id,
                        "run_id": run_id,
                        "table_name": tbl,
                        "frequency": sched["frequency"],
                        "recipient": sched.get("recipient", ""),
                        "executive_summary": summary["summary_text"],
                        "recommendations": summary["recommendations"],
                    },
                    notification_type="report_delivery",
                    dedup_key=f"sched:{schedule_id}:{now_dt.strftime('%Y-%m-%d-%H')}",
                    webhook_url=reports_url,
                )
            status = "completed"
            err = None
            if publisher is not None:
                publisher.publish(ActivityEvent(
                    event_type="automated_report_generated",
                    title=f"Scheduled {sched['frequency']} report generated for '{tbl}'",
                    message=f"Run {run_id} completed.",
                    table_name=tbl,
                    severity="info",
                    metadata={"schedule_id": schedule_id, "run_id": run_id},
                ))
        except Exception as exc:
            summary = {}
            err = str(exc)
            status = "failed"
            try:
                from app.api.main import WORKFLOW_FAILURE_COUNT
                WORKFLOW_FAILURE_COUNT.inc()
            except Exception:
                pass
            notif = self.alert_router.send_payload(
                {"schedule_id": schedule_id, "table_name": tbl, "error": err},
                notification_type="workflow_failure",
                dedup_key=f"sched_fail:{schedule_id}:{now_dt.strftime('%Y-%m-%d-%H')}",
                count_failure=False,
            )

        next_run = _next_run_iso(sched["frequency"], now_dt)
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                conn.execute(
                    """
                    INSERT INTO _scheduled_report_runs (
                        run_id, schedule_id, table_name, status, executive_summary,
                        report, notification_status, error, executed_at
                    ) VALUES (?, ?, ?, ?, ?, ?::JSON, ?::JSON, ?, ?)
                    """,
                    [
                        run_id,
                        schedule_id,
                        tbl,
                        status,
                        summary.get("summary_text", ""),
                        json.dumps(summary, default=str),
                        json.dumps(notif, default=str),
                        err,
                        now,
                    ],
                )
                conn.execute(
                    "UPDATE _scheduled_reports SET last_run_at = ?, next_run_at = ? WHERE schedule_id = ?",
                    [now, next_run, schedule_id],
                )

        return {
            "run_id": run_id,
            "schedule_id": schedule_id,
            "table_name": tbl,
            "status": status,
            "executive_summary": summary.get("summary_text", ""),
            "notification_status": notif,
            "error": err,
            "executed_at": now,
        }

    def run_due_schedules(self, duckdb_tool: Any, publisher: EventPublisher | None = None) -> list[dict[str, Any]]:
        """Execute all enabled schedules whose next_run_at <= now."""
        now_iso = datetime.now(timezone.utc).isoformat()
        due = [
            s for s in self.list_schedules()
            if s.get("enabled") and s.get("next_run_at") and str(s["next_run_at"]) <= now_iso
        ]
        return [self.execute_schedule(s["schedule_id"], duckdb_tool, publisher=publisher) for s in due]

    def list_schedule_runs(self, schedule_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_tables()
        cols = ["run_id", "schedule_id", "table_name", "status", "executive_summary", "report", "notification_status", "error", "executed_at"]
        query = f"SELECT {', '.join(cols)} FROM _scheduled_report_runs WHERE 1=1"
        params: list[Any] = []
        if schedule_id:
            query += " AND schedule_id = ?"
            params.append(schedule_id)
        query += " ORDER BY executed_at DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(self.database_path) as conn:
                rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(zip(cols, r))
            for jf in ("report", "notification_status"):
                if isinstance(item.get(jf), str):
                    try:
                        item[jf] = json.loads(item[jf])
                    except Exception:
                        item[jf] = {}
            out.append(item)
        return out
