"""DuckDB-backed persistent registries for upload jobs and upload cleaning previews."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import duckdb

_STORE_LOCK = threading.Lock()
DEFAULT_PREVIEW_TTL_SECONDS = 3600.0


def ensure_upload_tables(database_path: str) -> None:
    """Create _upload_jobs and _upload_previews tables in DuckDB if missing."""
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS _upload_jobs (
                    job_id VARCHAR PRIMARY KEY,
                    status VARCHAR,
                    stage VARCHAR,
                    total_files INTEGER,
                    completed_files INTEGER,
                    warning VARCHAR,
                    error VARCHAR,
                    result JSON,
                    created_at DOUBLE,
                    started_at DOUBLE,
                    finished_at DOUBLE,
                    elapsed_seconds DOUBLE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS _upload_previews (
                    preview_id VARCHAR PRIMARY KEY,
                    file_path VARCHAR,
                    filename VARCHAR,
                    sheet_name VARCHAR,
                    table_name VARCHAR,
                    status VARCHAR,
                    created_at DOUBLE,
                    expires_at DOUBLE
                )
                """
            )


def create_job(database_path: str, job: dict[str, Any]) -> None:
    """Persist a new upload job record."""
    ensure_upload_tables(database_path)
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO _upload_jobs (
                    job_id, status, stage, total_files, completed_files,
                    warning, error, result, created_at, started_at, finished_at, elapsed_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?::JSON, ?, ?, ?, ?)
                """,
                [
                    job["job_id"],
                    job.get("status", "queued"),
                    job.get("stage", "queued"),
                    int(job.get("total_files", 0)),
                    int(job.get("completed_files", 0)),
                    job.get("warning"),
                    job.get("error"),
                    json.dumps(job["result"], default=str) if job.get("result") is not None else None,
                    float(job.get("created_at", time.time())),
                    job.get("started_at"),
                    job.get("finished_at"),
                    job.get("elapsed_seconds"),
                ],
            )


def update_job(database_path: str, job_id: str, **updates: Any) -> dict[str, Any] | None:
    """Update fields on an existing persisted upload job."""
    if not updates:
        return get_job(database_path, job_id)
    ensure_upload_tables(database_path)
    allowed = {
        "status",
        "stage",
        "total_files",
        "completed_files",
        "warning",
        "error",
        "result",
        "started_at",
        "finished_at",
        "elapsed_seconds",
    }
    sets: list[str] = []
    params: list[Any] = []
    for key, val in updates.items():
        if key not in allowed:
            continue
        if key == "result":
            sets.append("result = ?::JSON")
            params.append(json.dumps(val, default=str) if val is not None else None)
        else:
            sets.append(f"{key} = ?")
            params.append(val)
    if not sets:
        return get_job(database_path, job_id)
    params.append(job_id)
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            conn.execute(f"UPDATE _upload_jobs SET {', '.join(sets)} WHERE job_id = ?", params)
    return get_job(database_path, job_id)


def get_job(database_path: str, job_id: str) -> dict[str, Any] | None:
    """Retrieve an upload job record by ID."""
    ensure_upload_tables(database_path)
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            row = conn.execute(
                """
                SELECT job_id, status, stage, total_files, completed_files,
                       warning, error, result, created_at, started_at, finished_at, elapsed_seconds
                FROM _upload_jobs WHERE job_id = ?
                """,
                [job_id],
            ).fetchone()
    if not row:
        return None
    result_raw = row[7]
    result_val = json.loads(result_raw) if isinstance(result_raw, str) else result_raw
    job: dict[str, Any] = {
        "job_id": row[0],
        "status": row[1],
        "stage": row[2],
        "total_files": row[3],
        "completed_files": row[4],
        "created_at": row[8],
    }
    if row[5] is not None:
        job["warning"] = row[5]
    if row[6] is not None:
        job["error"] = row[6]
    if result_val is not None:
        job["result"] = result_val
    if row[9] is not None:
        job["started_at"] = row[9]
    if row[10] is not None:
        job["finished_at"] = row[10]
    if row[11] is not None:
        job["elapsed_seconds"] = row[11]
    return job


def mark_interrupted_jobs_failed(database_path: str) -> int:
    """Mark any stale queued/running jobs left over from an abrupt process restart as failed."""
    ensure_upload_tables(database_path)
    now = time.time()
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            rows = conn.execute(
                "SELECT job_id FROM _upload_jobs WHERE status IN ('queued', 'running')"
            ).fetchall()
            if not rows:
                return 0
            conn.execute(
                """
                UPDATE _upload_jobs
                SET status = 'failed',
                    stage = 'failed',
                    error = COALESCE(error, 'Interrupted by server restart.'),
                    finished_at = COALESCE(finished_at, ?)
                WHERE status IN ('queued', 'running')
                """,
                [now],
            )
            return len(rows)


def prune_jobs(database_path: str, max_jobs: int = 100) -> None:
    """Delete oldest completed/failed jobs beyond max_jobs."""
    ensure_upload_tables(database_path)
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            rows = conn.execute(
                """
                SELECT job_id FROM _upload_jobs
                WHERE status IN ('completed', 'failed')
                ORDER BY COALESCE(finished_at, created_at) DESC
                """
            ).fetchall()
            if len(rows) > max_jobs:
                to_delete = [r[0] for r in rows[max_jobs:]]
                placeholders = ", ".join("?" for _ in to_delete)
                conn.execute(f"DELETE FROM _upload_jobs WHERE job_id IN ({placeholders})", to_delete)


def create_preview(database_path: str, preview: dict[str, Any], ttl_seconds: float | None = None) -> None:
    """Persist a pending upload preview record with expiration timestamp."""
    ensure_upload_tables(database_path)
    now = float(preview.get("created_at", time.time()))
    ttl = ttl_seconds if ttl_seconds is not None else DEFAULT_PREVIEW_TTL_SECONDS
    expires_at = float(preview.get("expires_at", now + ttl))
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO _upload_previews (
                    preview_id, file_path, filename, sheet_name, table_name, status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    preview["preview_id"],
                    preview["file_path"],
                    preview["filename"],
                    preview.get("sheet_name"),
                    preview.get("table_name"),
                    preview.get("status", "pending"),
                    now,
                    expires_at,
                ],
            )


def claim_preview(database_path: str, preview_id: str, target_status: str) -> tuple[str, dict[str, Any] | None]:
    """Atomically validate expiration and transition a pending preview to 'approved' or 'rejected'."""
    ensure_upload_tables(database_path)
    now = time.time()
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            row = conn.execute(
                """
                SELECT preview_id, file_path, filename, sheet_name, table_name, status, created_at, expires_at
                FROM _upload_previews WHERE preview_id = ?
                """,
                [preview_id],
            ).fetchone()
            if not row:
                return "not_found", None

            record = {
                "preview_id": row[0],
                "file_path": row[1],
                "filename": row[2],
                "sheet_name": row[3],
                "table_name": row[4],
                "status": row[5],
                "created_at": row[6],
                "expires_at": row[7],
            }
            if record["status"] == "rejected":
                return "not_found", record
            if record["status"] == "expired":
                return "expired", record
            if record["status"] != "pending":
                return "already_processed", record

            file_exists = bool(record["file_path"]) and Path(record["file_path"]).exists()
            is_expired = (record["expires_at"] is not None and now > float(record["expires_at"])) or (
                target_status == "approved" and not file_exists
            )
            if is_expired:
                conn.execute("UPDATE _upload_previews SET status = 'expired' WHERE preview_id = ?", [preview_id])
                if record["file_path"]:
                    Path(record["file_path"]).unlink(missing_ok=True)
                record["status"] = "expired"
                return "expired", record

            conn.execute(
                "UPDATE _upload_previews SET status = ? WHERE preview_id = ? AND status = 'pending'",
                [target_status, preview_id],
            )
            record["status"] = target_status
            return "ok", record


def prune_previews(database_path: str, max_previews: int = 50) -> None:
    """Clean up expired previews and keep table bounded."""
    ensure_upload_tables(database_path)
    now = time.time()
    with _STORE_LOCK:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            expired_rows = conn.execute(
                "SELECT preview_id, file_path FROM _upload_previews WHERE status = 'pending' AND expires_at < ?",
                [now],
            ).fetchall()
            for pid, fpath in expired_rows:
                conn.execute("UPDATE _upload_previews SET status = 'expired' WHERE preview_id = ?", [pid])
                if fpath:
                    Path(fpath).unlink(missing_ok=True)

            rows = conn.execute(
                "SELECT preview_id, file_path FROM _upload_previews ORDER BY created_at DESC"
            ).fetchall()
            if len(rows) > max_previews:
                for pid, fpath in rows[max_previews:]:
                    conn.execute("DELETE FROM _upload_previews WHERE preview_id = ?", [pid])
                    if fpath:
                        Path(fpath).unlink(missing_ok=True)
