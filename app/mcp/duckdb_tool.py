"""DuckDB MCP tools for uploads, schema inspection, and read-only queries."""

from contextlib import contextmanager
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import duckdb
import openpyxl
import pandas as pd
import pyarrow

from app.services.cleaning import CleaningResult, clean_dataset, sanitize_table_name
from app.services.relationship_detector import (
    delete_relationship as rel_delete,
    detect_relationships as rel_detect,
    ensure_relationships_table,
    get_relationships as rel_get,
    save_relationship as rel_save,
    update_relationship_status as rel_update_status,
)
from app.services.schema_profile import all_tables_prompt_text, build_schema_profile
from app.services.sql_guardrails import (
    QUERY_TIMEOUT_SECONDS,
    SQLValidationError,
    explain_sql,
    validate_sql,
)

LOGGER = logging.getLogger(__name__)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[str, threading.RLock] = {}


def get_duckdb_lock(database_path: str) -> threading.RLock:
    """Return a shared re-entrant lock per DuckDB file path to prevent config-mismatch errors."""
    key = ":memory:" if database_path == ":memory:" else str(Path(database_path).resolve())
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock


@contextmanager
def duckdb_connection(database_path: str, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a DuckDB connection under the shared per-path lock and explicitly close it on exit."""
    lock = get_duckdb_lock(database_path)
    lock.acquire()
    conn: duckdb.DuckDBPyConnection | None = None
    try:
        if database_path == ":memory:" or not read_only:
            conn = duckdb.connect(database_path)
        else:
            conn = duckdb.connect(database_path, read_only=True)
        if read_only:
            conn.execute("SET enable_external_access=false")
        yield conn
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        lock.release()


class _LockedDuckDBConnection:
    """Proxy around a DuckDB connection that holds the shared per-path lock until closed/exited."""

    def __init__(self, database_path: str, read_only: bool = False) -> None:
        self._lock = get_duckdb_lock(database_path)
        self._lock.acquire()
        self._released = False
        try:
            if database_path == ":memory:" or not read_only:
                self._conn = duckdb.connect(database_path)
            else:
                self._conn = duckdb.connect(database_path, read_only=True)
            if read_only:
                self._conn.execute("SET enable_external_access=false")
        except Exception:
            self._released = True
            self._lock.release()
            raise

    def __enter__(self) -> "_LockedDuckDBConnection":
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return self._conn.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.close()

    def close(self) -> None:
        if not self._released:
            self._released = True
            try:
                self._conn.close()
            except Exception:
                pass
            finally:
                self._lock.release()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def frame_to_serializable_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert pandas DataFrame to JSON-serializable list of dicts, converting timestamps and numpy types."""
    records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
    for row in records:
        for k, v in row.items():
            if isinstance(v, (pd.Timestamp, pd.Timedelta)):
                row[k] = v.isoformat() if hasattr(v, "isoformat") else str(v)
            elif hasattr(v, "isoformat") and callable(getattr(v, "isoformat")):
                row[k] = v.isoformat()
            elif hasattr(v, "item") and callable(getattr(v, "item")):
                try:
                    row[k] = v.item()
                except Exception:
                    pass
    return records


class DuckDBTool:
    """Owns all access to the embedded DuckDB database."""

    def __init__(self, database_path: str) -> None:
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self.database_path = database_path
        self._lock = get_duckdb_lock(database_path)
        self.last_cleaning_report: dict[str, Any] = {}
        self.last_dataset_report: dict[str, Any] = {}
        # Schema profile cache: {table_name: (row_count, profile_text)}
        # Invalidated when tables are uploaded or reset.
        self._schema_profile_cache: dict[str, tuple[int, str]] = {}
        # Column map cache: {table_name: [col_names]} — invalidated on upload/reset
        self._column_map_cache: dict[str, list[str]] | None = None
        # Schema types cache: {table_name: {col_name: duckdb_type}} — invalidated on upload/reset
        self._schema_types_cache: dict[str, dict[str, str]] | None = None
        # User tables cache
        self._user_tables_cache: list[str] | None = None
        self._ensure_metadata_tables()

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def _connect(self) -> _LockedDuckDBConnection:
        return _LockedDuckDBConnection(self.database_path, read_only=False)

    def _connect_read_only(self) -> _LockedDuckDBConnection:
        """Open a genuinely read-only DuckDB connection with external access disabled."""
        return _LockedDuckDBConnection(self.database_path, read_only=True)

    def _ensure_metadata_tables(self) -> None:
        """Create metadata tables for cleaning reports, column mappings, dataset reports, and relationships if missing."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _cleaning_reports (
                    table_name VARCHAR PRIMARY KEY,
                    report JSON,
                    created_at TIMESTAMP DEFAULT current_timestamp
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _column_mappings (
                    table_name VARCHAR PRIMARY KEY,
                    mapping JSON,
                    created_at TIMESTAMP DEFAULT current_timestamp
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _dataset_reports (
                    table_name VARCHAR,
                    version INTEGER,
                    report JSON,
                    created_at TIMESTAMP DEFAULT current_timestamp,
                    PRIMARY KEY (table_name, version)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _analysis_history (
                    analysis_id VARCHAR PRIMARY KEY,
                    table_name VARCHAR,
                    dataset_version INTEGER,
                    question VARCHAR,
                    generated_sql VARCHAR,
                    executed_at TIMESTAMP DEFAULT current_timestamp,
                    status VARCHAR,
                    error VARCHAR,
                    row_count INTEGER,
                    columns JSON,
                    result_snapshot JSON,
                    chart JSON,
                    answer VARCHAR,
                    key_insights JSON,
                    recommendations JSON,
                    limitations JSON,
                    sql_explanation VARCHAR
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _dataset_classifications (
                    table_name VARCHAR PRIMARY KEY,
                    dataset_version INTEGER NOT NULL DEFAULT 1,
                    schema_hash VARCHAR NOT NULL DEFAULT '',
                    classification JSON NOT NULL,
                    is_override BOOLEAN NOT NULL DEFAULT FALSE,
                    updated_at TIMESTAMP DEFAULT current_timestamp
                )
            """)
            ensure_relationships_table(conn)

    # ------------------------------------------------------------------
    # Table listing
    # ------------------------------------------------------------------

    def list_tables(self) -> list[str]:
        """Return user tables in the database (excluding metadata tables)."""
        with self._connect() as conn:
            all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        return [t for t in all_tables if not t.startswith("_")]

    def list_user_tables(self, force_refresh: bool = False) -> list[str]:
        """Return user tables excluding __raw and __vN snapshot tables, ordered with most recent first.
        Result is cached in-memory and refreshed only when force_refresh=True or after upload/reset.
        """
        with self._lock:
            if self._user_tables_cache is not None and not force_refresh:
                return list(self._user_tables_cache)

            def _is_user_tbl(t: str) -> bool:
                return not t.startswith("_") and not t.endswith("__raw") and "__v" not in t

            with self._connect() as conn:
                try:
                    rows = conn.execute(
                        "SELECT table_name FROM _cleaning_reports ORDER BY created_at DESC"
                    ).fetchall()
                    recent_tables = [r[0] for r in rows if _is_user_tbl(r[0])]
                    all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
                    user_tables = [t for t in all_tables if _is_user_tbl(t)]
                    ordered = [t for t in recent_tables if t in user_tables]
                    for t in user_tables:
                        if t not in ordered:
                            ordered.append(t)
                    self._user_tables_cache = ordered
                    return list(ordered)
                except Exception:
                    all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
                    result = [t for t in all_tables if _is_user_tbl(t)]
                    self._user_tables_cache = result
                    return list(result)

    def reset_database(self) -> None:
        """Drop all user tables and clear metadata to reset DuckDB completely."""
        with self._lock:
            with self._connect() as conn:
                all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall() if not row[0].startswith("_")]
                for table in all_tables:
                    conn.execute(f'DROP TABLE IF EXISTS "{table}"')
                try:
                    conn.execute("DELETE FROM _cleaning_reports")
                    conn.execute("DELETE FROM _column_mappings")
                    conn.execute("DELETE FROM _dataset_reports")
                    conn.execute("DELETE FROM _dataset_classifications")
                    conn.execute("DELETE FROM _table_relationships")
                except Exception:
                    LOGGER.warning("Failed to clear one or more metadata tables during reset", exc_info=True)
            self.last_cleaning_report = {}
            self.last_dataset_report = {}
            self._invalidate_caches()
            self._clear_pipeline_cache()

    def delete_dataset(self, table_name: str) -> dict[str, Any]:
        """Delete a user dataset, its raw/version snapshot tables, and associated metadata."""
        cleaned = (table_name or "").strip()
        if not cleaned or cleaned.startswith("_") or cleaned.endswith("__raw") or "__v" in cleaned:
            raise ValueError(f"Invalid dataset name '{table_name}'.")

        with self._lock:
            user_tables = self.list_user_tables(force_refresh=True)
            if cleaned not in user_tables:
                raise KeyError(f"Dataset '{cleaned}' not found.")

            with self._connect() as conn:
                all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
                version_prefix = f"{cleaned}__v"
                tables_to_drop = [
                    t
                    for t in all_tables
                    if t == cleaned
                    or t == f"{cleaned}__raw"
                    or (t.startswith(version_prefix) and t[len(version_prefix):].isdigit())
                ]
                for tbl in tables_to_drop:
                    conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')

                for stmt, params in [
                    ("DELETE FROM _cleaning_reports WHERE table_name = ?", [cleaned]),
                    ("DELETE FROM _column_mappings WHERE table_name = ?", [cleaned]),
                    ("DELETE FROM _dataset_reports WHERE table_name = ?", [cleaned]),
                    ("DELETE FROM _dataset_classifications WHERE table_name = ?", [cleaned]),
                    (
                        "DELETE FROM _table_relationships WHERE from_table = ? OR to_table = ?",
                        [cleaned, cleaned],
                    ),
                ]:
                    try:
                        conn.execute(stmt, params)
                    except Exception:
                        LOGGER.warning("Failed executing %s during dataset deletion", stmt, exc_info=True)

                if "_version_comparisons" in all_tables:
                    try:
                        conn.execute(
                            "DELETE FROM _version_comparisons WHERE table_name = ?",
                            [cleaned],
                        )
                    except Exception:
                        LOGGER.warning("Failed clearing _version_comparisons for '%s'", cleaned, exc_info=True)

            self._invalidate_caches()
            self._clear_pipeline_cache()
            return {
                "table_name": cleaned,
                "dropped_tables": tables_to_drop,
                "deleted": True,
            }

    def _invalidate_caches(self) -> None:
        """Clear all in-memory schema and profile caches after a table change."""
        with self._lock:
            self._schema_profile_cache.clear()
            self._column_map_cache = None
            self._schema_types_cache = None
            self._user_tables_cache = None

    def _clear_pipeline_cache(self) -> None:
        """Clear AutoAnalysisPipeline MEMORY_CACHE entries on database reset."""
        try:
            from app.analysis.pipeline import MEMORY_CACHE, _CACHE_LOCK
            with _CACHE_LOCK:
                MEMORY_CACHE.clear()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Read-only query execution
    # ------------------------------------------------------------------

    def execute_read_only(self, sql: str, timeout_seconds: float | None = None) -> list[dict[str, Any]]:
        """Execute one validated read-only query with timeout enforcement and return JSON-compatible records."""
        table_schema = self.get_table_schema_types()
        table_cols = {t: list(cols.keys()) for t, cols in table_schema.items()}
        validated_sql = validate_sql(sql, table_columns=table_cols, table_schema=table_schema)
        timeout = timeout_seconds if timeout_seconds is not None else QUERY_TIMEOUT_SECONDS
        with self._lock:
            with self._connect_read_only() as connection:
                timer = threading.Timer(timeout, connection.interrupt)
                timer.daemon = True
                timer.start()
                started = time.perf_counter()
                try:
                    frame = connection.execute(validated_sql).fetchdf()
                finally:
                    timer.cancel()
                    try:
                        from app.api.main import SQL_EXECUTION_LATENCY
                        SQL_EXECUTION_LATENCY.observe(time.perf_counter() - started)
                    except Exception:
                        pass
        return frame_to_serializable_records(frame)

    def explain_query(self, sql: str, timeout_seconds: float | None = None) -> str | None:
        """Run EXPLAIN on a read-only connection to pre-validate SQL. Returns error message or None."""
        table_schema = self.get_table_schema_types()
        table_cols = {t: list(cols.keys()) for t, cols in table_schema.items()}
        try:
            clean_sql = validate_sql(sql, table_columns=table_cols, table_schema=table_schema)
        except SQLValidationError as exc:
            return str(exc)
        timeout = timeout_seconds if timeout_seconds is not None else min(QUERY_TIMEOUT_SECONDS, 10)
        with self._lock:
            with self._connect_read_only() as connection:
                timer = threading.Timer(timeout, connection.interrupt)
                timer.daemon = True
                timer.start()
                try:
                    return explain_sql(clean_sql, connection)
                finally:
                    timer.cancel()

    # ------------------------------------------------------------------
    # File loading with cleaning pipeline & dataset report assembly
    # ------------------------------------------------------------------

    def load_file(
        self,
        file_path: str,
        table_name: str,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> int:
        """Load a file into DuckDB with the full cleaning pipeline and report assembly.

        Pipeline: read -> keep raw -> databroom clean -> type inference -> load -> report.
        Raw data is preserved in <table_name>__raw.
        """
        if not _IDENTIFIER.fullmatch(table_name):
            raise ValueError(f"Invalid table name: {table_name!r}")

        suffix = Path(file_path).suffix.lower()
        supported = {".csv", ".json", ".xlsx", ".parquet"}
        if suffix not in supported:
            raise ValueError(f"Unsupported file type: {suffix}")

        # --- Read & clean before mutating DuckDB ------------------------------
        original_frame = self._read_file(file_path, suffix)
        result: CleaningResult = clean_dataset(original_frame, table_name)

        raw_table = f"{table_name}__raw"
        with self._lock:
            with self._connect() as conn:
                conn.begin()
                try:
                    conn.register("_raw_upload", original_frame)
                    conn.execute(f'CREATE OR REPLACE TABLE "{raw_table}" AS SELECT * FROM _raw_upload')
                    conn.register("_cleaned_upload", result.cleaned_df)
                    conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM _cleaned_upload')
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise

            self.last_cleaning_report = result.report
            self._save_metadata(table_name, result)
            self.generate_and_save_dataset_report(table_name, result, model=model, base_url=base_url)

            LOGGER.info(
                "Loaded table %s: %d rows (%d raw), quality=%d/100",
                table_name, len(result.cleaned_df), len(original_frame),
                result.report.get("quality_score", 0),
            )
            self._invalidate_caches()
            return len(result.cleaned_df)

    def get_persisted_classification(self, table_name: str) -> dict[str, Any] | None:
        """Retrieve persisted domain classification record for a table if present."""
        self._ensure_metadata_tables()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT dataset_version, schema_hash, classification, is_override, updated_at
                FROM _dataset_classifications
                WHERE table_name = ?
                """,
                [table_name],
            ).fetchone()
            if not row:
                return None
            raw_cls = row[2]
            parsed = json.loads(raw_cls) if isinstance(raw_cls, str) else dict(raw_cls or {})
            parsed["dataset_version"] = int(row[0] or 1)
            parsed["schema_hash"] = str(row[1] or parsed.get("schema_hash", ""))
            parsed["is_override"] = bool(row[3])
            if row[4] is not None:
                parsed["updated_at"] = str(row[4])
            return parsed

    def save_persisted_classification(
        self,
        table_name: str,
        classification: dict[str, Any],
        dataset_version: int = 1,
        schema_hash: str = "",
        is_override: bool = False,
    ) -> dict[str, Any]:
        """Persist domain classification against a dataset version and schema hash."""
        self._ensure_metadata_tables()
        payload = dict(classification)
        payload["dataset_version"] = int(dataset_version)
        payload["schema_hash"] = schema_hash or str(payload.get("schema_hash", ""))
        payload["is_override"] = bool(is_override)
        serialized = json.dumps(payload, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO _dataset_classifications (
                    table_name, dataset_version, schema_hash, classification, is_override, updated_at
                )
                VALUES (?, ?, ?, ?, ?, current_timestamp)
                ON CONFLICT (table_name) DO UPDATE SET
                    dataset_version = excluded.dataset_version,
                    schema_hash = excluded.schema_hash,
                    classification = excluded.classification,
                    is_override = excluded.is_override,
                    updated_at = excluded.updated_at
                """,
                [table_name, int(dataset_version), payload["schema_hash"], serialized, bool(is_override)],
            )
        return payload

    def get_or_compute_domain_classification(
        self,
        table_name: str,
        columns: list[str] | None = None,
        dtypes: dict[str, str] | None = None,
        sample_rows: list[dict[str, Any]] | None = None,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        use_llm: bool | None = None,
        force_recalculate: bool = False,
        clear_override: bool = False,
    ) -> dict[str, Any]:
        """Return persisted classification when valid for current version/schema, else compute and persist."""
        from app.services.domain_classifier import classify_domain, compute_schema_hash

        if columns is None or dtypes is None:
            profile = build_schema_profile(self.database_path, table_name)
            columns = [c["name"] for c in profile.get("columns", [])]
            dtypes = {c["name"]: c["type"] for c in profile.get("columns", [])}

        if sample_rows is None:
            with self._connect() as conn:
                sample_df = conn.execute(f'SELECT * FROM "{table_name}" LIMIT 5').fetchdf()
                sample_rows = frame_to_serializable_records(sample_df)

        with self._connect() as conn:
            ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 1) FROM _dataset_reports WHERE table_name = ?",
                [table_name],
            ).fetchone()
            dataset_version = int(ver_row[0]) if ver_row and ver_row[0] else 1

        schema_hash = compute_schema_hash(table_name, columns, dtypes, sample_rows)
        persisted = self.get_persisted_classification(table_name)
        if persisted:
            if persisted.get("is_override") and not clear_override:
                return persisted
            if (
                not force_recalculate
                and persisted.get("schema_hash") == schema_hash
                and int(persisted.get("dataset_version", 1)) == dataset_version
            ):
                return persisted

        if use_llm is None:
            import os
            use_llm = os.getenv("DATAPILOT_UPLOAD_USE_LLM", "true").strip().lower() in {"1", "true", "yes"}

        computed = classify_domain(
            columns,
            dtypes,
            sample_rows,
            model=model,
            base_url=base_url,
            table_name=table_name,
            use_llm=use_llm,
        )
        return self.save_persisted_classification(
            table_name,
            computed,
            dataset_version=dataset_version,
            schema_hash=schema_hash,
            is_override=False,
        )

    def override_domain_classification(
        self,
        table_name: str,
        domain: str,
        subdomain: str | None = None,
        analytical_context: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Manually override and persist a dataset's domain classification."""
        from app.services.domain_classifier import compute_schema_hash, normalize_domain_label

        if table_name not in self.list_user_tables(force_refresh=True):
            raise KeyError(f"Dataset '{table_name}' not found.")

        existing = self.get_persisted_classification(table_name) or {}
        profile = build_schema_profile(self.database_path, table_name)
        columns = [c["name"] for c in profile.get("columns", [])]
        dtypes = {c["name"]: c["type"] for c in profile.get("columns", [])}
        schema_hash = existing.get("schema_hash") or compute_schema_hash(table_name, columns, dtypes, [])

        with self._connect() as conn:
            ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 1) FROM _dataset_reports WHERE table_name = ?",
                [table_name],
            ).fetchone()
            dataset_version = int(ver_row[0]) if ver_row and ver_row[0] else 1

        normalized_domain = normalize_domain_label(domain) if domain else "Other"
        updated = {
            **existing,
            "domain": normalized_domain,
            "subdomain": (subdomain or "").strip() or existing.get("subdomain") or normalized_domain,
            "analytical_context": (analytical_context or "").strip() or existing.get("analytical_context") or "Custom Domain Analytics",
            "confidence": 1.0,
            "reason": (reason or "").strip() or f"User manually set domain to '{normalized_domain}'.",
            "source": "user_override",
            "is_override": True,
            "schema_hash": schema_hash,
            "dataset_version": dataset_version,
        }
        saved = self.save_persisted_classification(
            table_name,
            updated,
            dataset_version=dataset_version,
            schema_hash=schema_hash,
            is_override=True,
        )

        # Keep latest persisted dataset report in sync if present
        latest_report = self.get_dataset_report(table_name)
        if latest_report:
            latest_report["domain"] = saved
            with self._connect() as conn:
                conn.execute(
                    "UPDATE _dataset_reports SET report = ? WHERE table_name = ? AND version = ?",
                    [json.dumps(latest_report, default=str), table_name, int(latest_report.get("version", dataset_version))],
                )
        return saved

    def generate_and_save_dataset_report(
        self,
        table_name: str,
        result: CleaningResult,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> dict[str, Any]:
        """Run profiling + quality + domain classification, assemble report, and persist to _dataset_reports table."""
        profile = build_schema_profile(self.database_path, table_name)

        with self._connect() as conn:
            sample_df = conn.execute(f'SELECT * FROM "{table_name}" LIMIT 5').fetchdf()
            sample_rows = frame_to_serializable_records(sample_df)

        columns = [c["name"] for c in profile.get("columns", [])]
        dtypes = {c["name"]: c["type"] for c in profile.get("columns", [])}
        domain_info = self.get_or_compute_domain_classification(
            table_name=table_name,
            columns=columns,
            dtypes=dtypes,
            sample_rows=sample_rows,
            model=model,
            base_url=base_url,
        )

        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM _dataset_reports WHERE table_name = ?",
                [table_name],
            ).fetchone()
            version = (row[0] if row else 0) + 1

        report: dict[str, Any] = {
            "table_name": table_name,
            "version": version,
            "rows_raw": result.report.get("rows_before", profile.get("row_count", 0)),
            "rows_clean": profile.get("row_count", 0),
            "columns_count": len(columns),
            "quality": {
                "raw_score": result.report.get("raw_score", 0),
                "clean_score": result.report.get("clean_score", 0),
                "issues": result.report.get("issues", []),
            },
            "domain": domain_info,
            "profile": profile,
            "cleaning_summary": result.report,
        }

        with self._connect() as conn:
            conn.execute(
                """INSERT INTO _dataset_reports (table_name, version, report, created_at)
                   VALUES (?, ?, ?::JSON, current_timestamp)""",
                [table_name, version, json.dumps(report, default=str)],
            )

        self.last_dataset_report = report
        return report

    def save_dataset_report(self, table_name: str, report: dict[str, Any]) -> int:
        """Persist a dataset report dictionary to _dataset_reports table."""
        with self._lock:
            self._ensure_metadata_tables()
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM _dataset_reports WHERE table_name = ?",
                    [table_name],
                ).fetchone()
                version = (row[0] if row else 0) + 1
                report["version"] = version
                report["table_name"] = table_name

                conn.execute(
                    """INSERT INTO _dataset_reports (table_name, version, report, created_at)
                       VALUES (?, ?, ?::JSON, current_timestamp)""",
                    [table_name, version, json.dumps(report, default=str)],
                )
            self.last_dataset_report = report
            return version

    def get_dataset_report(self, table_name: str, version: int | None = None) -> dict[str, Any] | None:
        """Retrieve dataset report for a table, optionally for a specific version."""
        try:
            with self._connect() as conn:
                if version is not None:
                    row = conn.execute(
                        "SELECT report FROM _dataset_reports WHERE table_name = ? AND version = ?",
                        [table_name, version],
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT report FROM _dataset_reports WHERE table_name = ? ORDER BY version DESC LIMIT 1",
                        [table_name],
                    ).fetchone()
                if row and row[0]:
                    return json.loads(row[0])
        except Exception:
            LOGGER.warning("Failed to fetch dataset report for %s", table_name, exc_info=True)

        # On-demand fallback generation if table exists in DuckDB
        if table_name in self.list_user_tables():
            try:
                LOGGER.info("On-demand dataset report generation for existing table: %s", table_name)
                generated = self._generate_report_for_existing_table(table_name)
                if generated:
                    return generated
            except Exception as e:
                LOGGER.warning("On-demand report generation failed for %s: %s", table_name, e)

        return None

    def _generate_report_for_existing_table(self, table_name: str) -> dict[str, Any]:
        """Generate, persist, and return a report on-the-fly for any table present in DuckDB."""
        from app.services.domain_classifier import _fallback_domain_heuristic
        from app.services.schema_profile import build_schema_profile

        profile = build_schema_profile(self.database_path, table_name)
        columns = [c["name"] for c in profile.get("columns", [])]
        dtypes = {c["name"]: c["type"] for c in profile.get("columns", [])}
        domain_info = _fallback_domain_heuristic(columns, dtypes)

        row_count = profile.get("row_count", 0)
        report: dict[str, Any] = {
            "title": f"DataPilot Dataset Report: {domain_info.get('domain', 'General').title()} Data",
            "table_name": table_name,
            "version": 1,
            "rows_raw": row_count,
            "rows_clean": row_count,
            "columns_count": len(columns),
            "quality": {
                "raw_score": 100,
                "clean_score": 100,
                "issues": [],
            },
            "domain": domain_info,
            "profile": profile,
            "executive_summary": (
                f"Dataset '{table_name}' contains {row_count:,} records across {len(columns)} columns in the {domain_info.get('domain', 'General')} domain. "
                "Automated profiling has indexed all column statistics, types, and primary analytical dimensions."
            ),
            "key_metrics": {
                "Total Records": f"{row_count:,}",
                "Total Columns": f"{len(columns):,}",
                "Data Quality Score": "100/100",
                "Domain": domain_info.get("domain", "General"),
            },
            "recommendations": [
                f"Explore '{domain_info.get('likely_kpis', ['metrics'])[0]}' trends across key business segments." if domain_info.get("likely_kpis") else "Analyze numeric variables across segments.",
                "Inspect high-cardinality dimensions for categorical clustering.",
                "Use the Chat Assistant to ask natural language analytical questions on this dataset.",
            ],
            "data_limitations": [],
            "sections": [],
            "charts": [],
            "cleaning_summary": {
                "rows_before": row_count,
                "rows_after": row_count,
                "duplicates_removed": 0,
            },
        }
        self.save_dataset_report(table_name, report)
        return report

    def get_all_dataset_summaries(self) -> list[dict[str, Any]]:
        """Return list of all loaded datasets with latest version and report summary (instant non-blocking)."""
        # API uploads write directly to DuckDB, so they bypass load_dataset's
        # normal cache invalidation path.
        with self._lock:
            user_tables = self.list_user_tables(force_refresh=True)
            summaries: list[dict[str, Any]] = []
            with self._connect() as conn:
                for tbl in user_tables:
                    row = conn.execute(
                        "SELECT report FROM _dataset_reports WHERE table_name = ? ORDER BY version DESC LIMIT 1",
                        [tbl],
                    ).fetchone()
                    if row and row[0]:
                        try:
                            report = json.loads(row[0])
                            summaries.append({
                                "table_name": tbl,
                                "version": report.get("version", 1),
                                "rows_clean": report.get("rows_clean", 0),
                                "domain": report.get("domain", {}).get("domain", "Unknown"),
                                "clean_score": report.get("quality", {}).get("clean_score", 0),
                                "report": {"version": report.get("version", 1), "title": report.get("title", "")},
                            })
                            continue
                        except Exception:
                            pass

                    # If no report saved yet, provide instant lightweight summary
                    try:
                        cnt = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
                    except Exception:
                        cnt = 0
                    summaries.append({
                        "table_name": tbl,
                        "version": 1,
                        "rows_clean": cnt,
                        "domain": "General",
                        "clean_score": 100,
                        "report": None,
                    })
            return summaries

    @staticmethod
    def _read_file(file_path: str, suffix: str) -> pd.DataFrame:
        """Read a file into a DataFrame using the unified ingestion module."""
        from app.services.ingestion import load_tabular_file

        return load_tabular_file(file_path, filename=f"upload{suffix}", enforce_limits=False).df

    def _save_metadata(self, table_name: str, result: CleaningResult) -> None:
        """Persist cleaning report and column mapping to DuckDB metadata tables."""
        try:
            report_json = json.dumps(result.report, default=str)
            mapping_json = json.dumps(result.column_mapping, default=str)
            with self._connect() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO _cleaning_reports (table_name, report, created_at)
                       VALUES (?, ?::JSON, current_timestamp)""",
                    [table_name, report_json],
                )
                conn.execute(
                    """INSERT OR REPLACE INTO _column_mappings (table_name, mapping, created_at)
                       VALUES (?, ?::JSON, current_timestamp)""",
                    [table_name, mapping_json],
                )
        except Exception:
            LOGGER.warning("Failed to persist metadata for %s", table_name, exc_info=True)

    # ------------------------------------------------------------------
    # Schema context & relationships for LLM prompts
    # ------------------------------------------------------------------

    def get_relationships(self, status: str | None = None) -> list[dict[str, Any]]:
        """Retrieve detected table relationships from metadata table."""
        return rel_get(self.database_path, status=status)

    def detect_relationships(self, auto_persist: bool = True) -> list[dict[str, Any]]:
        """Run cross-table relationship detection across all user tables."""
        return rel_detect(self.database_path, auto_persist=auto_persist)

    def update_relationship_status(self, rel_id: str, status: str) -> bool:
        """Update status of a relationship ('confirmed', 'suggested', 'rejected')."""
        return rel_update_status(self.database_path, rel_id, status)

    def save_relationship(self, rel: dict[str, Any]) -> None:
        """Save a new or edited relationship."""
        rel_save(self.database_path, rel)

    def delete_relationship(self, rel_id: str) -> bool:
        """Delete a relationship by ID."""
        return rel_delete(self.database_path, rel_id)

    def relationships_prompt_text(self, status: str = "confirmed") -> str:
        """Render confirmed relationships for LLM prompt injection."""
        rels = self.get_relationships(status=status)
        if not rels:
            return "Confirmed Table Relationships:\nNo confirmed table relationships."
        lines = ["Confirmed Table Relationships (Foreign Keys & Joins):"]
        for r in rels:
            lines.append(
                f"- \"{r['from_table']}\".\"{r['from_column']}\" -> \"{r['to_table']}\".\"{r['to_column']}\" "
                f"({r.get('cardinality', 'many-to-one')}, {float(r.get('overlap_ratio', 1.0)) * 100:.0f}% overlap, "
                f"confidence: {float(r.get('confidence', 1.0)):.2f}) [{r.get('status', 'confirmed').upper()}]"
            )
        return "\n".join(lines)

    def schema_context(self, tables: list[str] | None = None) -> str:
        """Return a rich schema profile and confirmed relationships for all (or scoped) user tables.
        Profiles are cached per-table keyed by (table_name, row_count) so repeated queries
        do not re-run all the profiling SQL.
        """
        from app.services.schema_profile import build_schema_profile, profile_to_prompt_text

        # API uploads write directly to DuckDB, so they bypass load_dataset's
        # normal cache invalidation path.
        user_tables = self.list_user_tables(force_refresh=True)
        if not user_tables:
            return "No tables are loaded."

        if tables is not None:
            scoped_set = {t.lower() for t in tables}
            target_tables = [t for t in user_tables if t.lower() in scoped_set]
            if not target_tables:
                target_tables = user_tables
        else:
            target_tables = user_tables

        profile_parts: list[str] = []
        row_counts: dict[str, int] = {}
        with self._connect() as conn:
            for table in target_tables:
                if table.startswith("_") or table.endswith("__raw"):
                    continue
                try:
                    row_counts[table] = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                except Exception:
                    LOGGER.warning("Failed to count rows for table %s in schema_context", table, exc_info=True)

        for table, row_count in row_counts.items():
            try:
                cached = self._schema_profile_cache.get(table)
                if cached is not None and cached[0] == row_count:
                    profile_parts.append(cached[1])
                    continue
                # Cache miss: build profile and store it
                profile = build_schema_profile(self.database_path, table)
                text = profile_to_prompt_text(profile)
                self._schema_profile_cache[table] = (row_count, text)
                profile_parts.append(text)
            except Exception:
                LOGGER.warning("Failed to profile table %s for schema_context", table, exc_info=True)

        schema_text = "\n\n".join(profile_parts) if profile_parts else "No tables are loaded."
        if tables is not None and len(target_tables) == 1:
            return schema_text
        rel_text = self.relationships_prompt_text(status="confirmed")
        return f"{schema_text}\n\n{rel_text}"

    def get_table_schema_types(self, force_refresh: bool = False) -> dict[str, dict[str, str]]:
        """Return map of {table_name: {col_name: duckdb_type}} for all user tables via DESCRIBE."""
        with self._lock:
            if self._schema_types_cache is not None and not force_refresh:
                return {t: dict(cols) for t, cols in self._schema_types_cache.items()}

            schema_types: dict[str, dict[str, str]] = {}
            with self._connect() as conn:
                for tbl in self.list_user_tables(force_refresh=force_refresh):
                    try:
                        cols = conn.execute(f'DESCRIBE "{tbl}"').fetchall()
                        schema_types[tbl] = {str(r[0]): str(r[1]) for r in cols}
                    except Exception:
                        pass
            self._schema_types_cache = schema_types
            self._column_map_cache = {t: list(cols.keys()) for t, cols in schema_types.items()}
            return {t: dict(cols) for t, cols in schema_types.items()}

    def get_table_columns_map(self, force_refresh: bool = False) -> dict[str, list[str]]:
        """Return map of {table_name: [column_names]} for all user tables. Cached in-memory."""
        schema_types = self.get_table_schema_types(force_refresh=force_refresh)
        return {t: list(cols.keys()) for t, cols in schema_types.items()}

    def get_table_row_counts(self, tables: list[str] | None = None) -> dict[str, int]:
        """Return row counts for specified user tables."""
        target_tables = tables or self.list_user_tables()
        counts: dict[str, int] = {}
        with self._connect() as conn:
            for tbl in target_tables:
                try:
                    c = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
                    counts[tbl] = int(c)
                except Exception:
                    counts[tbl] = 0
        return counts

    def get_column_mapping(self, table_name: str) -> dict[str, str]:
        """Retrieve the raw->clean column mapping for a table."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT mapping FROM _column_mappings WHERE table_name = ?",
                    [table_name],
                ).fetchone()
                if row:
                    return json.loads(row[0])
        except Exception:
            pass
        return {}

    def get_all_column_names(self) -> list[str]:
        """Return all column names across all user tables (for fuzzy matching)."""
        columns: list[str] = []
        with self._connect() as conn:
            for table in self.list_user_tables():
                try:
                    cols = conn.execute(f'DESCRIBE "{table}"').fetchall()
                    columns.extend(row[0] for row in cols)
                except Exception:
                    pass
        return columns

    def dataset_overview(self, tables: list[str] | None = None) -> dict[str, Any]:
        """Return bounded metadata and a sample for conversational dataset walkthroughs."""
        all_tables = self.list_user_tables()
        if tables:
            wanted = {t.lower() for t in tables}
            target_tables = [t for t in all_tables if t.lower() in wanted]
        else:
            target_tables = all_tables
        overview: dict[str, Any] = {"tables": []}
        with self._connect() as connection:
            for table in target_tables:
                try:
                    profile = build_schema_profile(self.database_path, table)
                    sample = connection.execute(f'SELECT * FROM "{table}" LIMIT 10').fetchdf()
                    overview["tables"].append(
                        {
                            "name": table,
                            "row_count": profile["row_count"],
                            "columns": profile["columns"],
                            "sample": frame_to_serializable_records(sample),
                        }
                    )
                except Exception:
                    LOGGER.warning("Failed to build overview for %s", table, exc_info=True)
        return overview

    # ------------------------------------------------------------------
    # Persistent Analysis History CRUD
    # ------------------------------------------------------------------

    def save_analysis_history(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist an analysis execution record to _analysis_history."""
        import uuid

        self._ensure_metadata_tables()
        analysis_id = str(record.get("analysis_id") or uuid.uuid4().hex)
        table_name = str(record.get("table_name") or "")
        dataset_version = record.get("dataset_version")
        if dataset_version is None and table_name:
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT COALESCE(MAX(version), 1) FROM _dataset_reports WHERE table_name = ?",
                        [table_name],
                    ).fetchone()
                    dataset_version = int(row[0]) if row else 1
            except Exception:
                dataset_version = 1
        dataset_version = int(dataset_version or 1)

        snapshot = list(record.get("result_snapshot") or [])[:200]
        columns = list(record.get("columns") or [])
        row_count = int(record.get("row_count") if record.get("row_count") is not None else len(snapshot))
        status = str(record.get("status") or ("failed" if record.get("error") else "success"))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO _analysis_history (
                    analysis_id, table_name, dataset_version, question, generated_sql,
                    executed_at, status, error, row_count, columns, result_snapshot,
                    chart, answer, key_insights, recommendations, limitations, sql_explanation
                ) VALUES (?, ?, ?, ?, ?, current_timestamp, ?, ?, ?, ?::JSON, ?::JSON, ?::JSON, ?, ?::JSON, ?::JSON, ?::JSON, ?)
                """,
                [
                    analysis_id,
                    table_name,
                    dataset_version,
                    str(record.get("question") or ""),
                    str(record.get("generated_sql") or ""),
                    status,
                    record.get("error"),
                    row_count,
                    json.dumps(columns, default=str),
                    json.dumps(snapshot, default=str),
                    json.dumps(record.get("chart"), default=str) if record.get("chart") is not None else "null",
                    str(record.get("answer") or ""),
                    json.dumps(list(record.get("key_insights") or []), default=str),
                    json.dumps(list(record.get("recommendations") or []), default=str),
                    json.dumps(list(record.get("limitations") or []), default=str),
                    record.get("sql_explanation"),
                ],
            )

        return self.get_analysis_history(analysis_id) or {
            "analysis_id": analysis_id,
            "table_name": table_name,
            "dataset_version": dataset_version,
            "question": str(record.get("question") or ""),
            "generated_sql": str(record.get("generated_sql") or ""),
            "status": status,
        }

    @staticmethod
    def _decode_history_row(row: tuple[Any, ...]) -> dict[str, Any]:
        cols = [
            "analysis_id", "table_name", "dataset_version", "question", "generated_sql",
            "executed_at", "status", "error", "row_count", "columns", "result_snapshot",
            "chart", "answer", "key_insights", "recommendations", "limitations", "sql_explanation",
        ]
        rec = dict(zip(cols, row))
        if hasattr(rec.get("executed_at"), "isoformat"):
            rec["executed_at"] = rec["executed_at"].isoformat()
        for json_field, default in (
            ("columns", []),
            ("result_snapshot", []),
            ("chart", None),
            ("key_insights", []),
            ("recommendations", []),
            ("limitations", []),
        ):
            val = rec.get(json_field)
            if isinstance(val, str):
                try:
                    rec[json_field] = json.loads(val)
                except Exception:
                    rec[json_field] = default
            elif val is None:
                rec[json_field] = default
        return rec

    def list_analysis_history(
        self,
        limit: int = 50,
        offset: int = 0,
        table_name: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        """List or search persisted analysis history records ordered by most recent first."""
        self._ensure_metadata_tables()
        query = (
            "SELECT analysis_id, table_name, dataset_version, question, generated_sql, "
            "executed_at, status, error, row_count, columns, result_snapshot, "
            "chart, answer, key_insights, recommendations, limitations, sql_explanation "
            "FROM _analysis_history WHERE 1=1"
        )
        params: list[Any] = []
        if table_name:
            query += " AND LOWER(table_name) = LOWER(?)"
            params.append(table_name)
        if search and search.strip():
            pat = f"%{search.strip().lower()}%"
            query += " AND (LOWER(question) LIKE ? OR LOWER(generated_sql) LIKE ? OR LOWER(answer) LIKE ? OR LOWER(table_name) LIKE ?)"
            params.extend([pat, pat, pat, pat])
        query += " ORDER BY executed_at DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._decode_history_row(r) for r in rows]

    def get_analysis_history(self, analysis_id: str) -> dict[str, Any] | None:
        """Retrieve a single analysis history record by analysis_id."""
        self._ensure_metadata_tables()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT analysis_id, table_name, dataset_version, question, generated_sql, "
                "executed_at, status, error, row_count, columns, result_snapshot, "
                "chart, answer, key_insights, recommendations, limitations, sql_explanation "
                "FROM _analysis_history WHERE analysis_id = ?",
                [analysis_id],
            ).fetchone()
        return self._decode_history_row(row) if row else None

    def delete_analysis_history(self, analysis_id: str) -> bool:
        """Delete an analysis history record by analysis_id. Returns True if a row existed."""
        self._ensure_metadata_tables()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM _analysis_history WHERE analysis_id = ?",
                [analysis_id],
            ).fetchone()
            if not existing:
                return False
            conn.execute("DELETE FROM _analysis_history WHERE analysis_id = ?", [analysis_id])
            return True
