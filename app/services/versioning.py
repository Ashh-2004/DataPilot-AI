"""Dataset version listing, schema/KPI/quality/key-based record comparison, and comparison persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import uuid
from typing import Any

import duckdb
import pandas as pd


def ensure_version_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """Ensure _version_comparisons metadata table exists."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS _version_comparisons (
            comparison_id VARCHAR PRIMARY KEY,
            table_name VARCHAR,
            from_version INTEGER,
            to_version INTEGER,
            report JSON,
            created_at VARCHAR
        )
    """)


def save_version_snapshot(duckdb_path: str, table_name: str, version: int, df: pd.DataFrame) -> str:
    """Persist an immutable versioned table snapshot (<table_name>__v<version>) in DuckDB."""
    snap_table = f"{table_name}__v{int(version)}"
    with duckdb.connect(duckdb_path) as conn:
        conn.register("_snap_df", df)
        conn.execute(f'CREATE OR REPLACE TABLE "{snap_table}" AS SELECT * FROM _snap_df')
    return snap_table


def list_dataset_versions(duckdb_tool: Any, table_name: str) -> list[dict[str, Any]]:
    """List all saved report versions for a dataset ordered newest-first."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(duckdb_tool.database_path) as conn:
        rows = conn.execute(
            "SELECT version, report, created_at FROM _dataset_reports WHERE table_name = ? ORDER BY version DESC",
            [table_name],
        ).fetchall()

    versions: list[dict[str, Any]] = []
    for ver, rep_json, created_at in rows:
        rep = json.loads(rep_json) if isinstance(rep_json, str) else (rep_json or {})
        versions.append({
            "table_name": table_name,
            "version": int(ver),
            "rows_clean": rep.get("rows_clean", 0),
            "columns_count": rep.get("columns_count", 0),
            "clean_score": rep.get("quality", {}).get("clean_score", 100),
            "raw_score": rep.get("quality", {}).get("raw_score", 100),
            "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
        })
    return versions


def compare_dataset_versions(
    duckdb_tool: Any,
    table_name: str,
    from_version: int | None = None,
    to_version: int | None = None,
) -> dict[str, Any]:
    """Compare two versions of a dataset (schema, types, key-based records, KPIs, quality) and persist report."""
    versions = list_dataset_versions(duckdb_tool, table_name)
    if len(versions) < 2 and (from_version is None or to_version is None):
        raise ValueError(f"Need at least 2 versions of '{table_name}' to compare.")

    if to_version is None:
        to_version = versions[0]["version"]
    if from_version is None:
        from_version = versions[1]["version"]

    rep_from = duckdb_tool.get_dataset_report(table_name, version=from_version)
    rep_to = duckdb_tool.get_dataset_report(table_name, version=to_version)
    if not rep_from or not rep_to:
        raise ValueError(f"Could not load reports for '{table_name}' versions {from_version} and {to_version}.")

    cols_from = {c["name"]: c for c in rep_from.get("profile", {}).get("columns", []) if isinstance(c, dict)}
    cols_to = {c["name"]: c for c in rep_to.get("profile", {}).get("columns", []) if isinstance(c, dict)}

    added_columns = sorted(set(cols_to.keys()) - set(cols_from.keys()))
    removed_columns = sorted(set(cols_from.keys()) - set(cols_to.keys()))
    type_changes = [
        {"column": c, "from_type": cols_from[c].get("type"), "to_type": cols_to[c].get("type")}
        for c in sorted(set(cols_from.keys()) & set(cols_to.keys()))
        if cols_from[c].get("type") != cols_to[c].get("type")
    ]

    # Quality comparison
    q_from = rep_from.get("quality", {})
    q_to = rep_to.get("quality", {})
    quality_comparison = {
        "from_clean_score": q_from.get("clean_score", 100),
        "to_clean_score": q_to.get("clean_score", 100),
        "score_delta": round(float(q_to.get("clean_score", 100)) - float(q_from.get("clean_score", 100)), 2),
        "from_rows": rep_from.get("rows_clean", 0),
        "to_rows": rep_to.get("rows_clean", 0),
        "row_delta": int(rep_to.get("rows_clean", 0)) - int(rep_from.get("rows_clean", 0)),
    }

    # KPI comparisons from column profiles
    kpi_comparisons: list[dict[str, Any]] = []
    for col in sorted(set(cols_from.keys()) & set(cols_to.keys())):
        m_from = cols_from[col].get("mean")
        m_to = cols_to[col].get("mean")
        if isinstance(m_from, (int, float)) and isinstance(m_to, (int, float)):
            kpi_comparisons.append({
                "column": col,
                "from_mean": round(float(m_from), 4),
                "to_mean": round(float(m_to), 4),
                "mean_delta": round(float(m_to) - float(m_from), 4),
                "from_max": cols_from[col].get("max"),
                "to_max": cols_to[col].get("max"),
            })

    # Key-based record comparison (never positional!)
    pks_from = set(rep_from.get("profile", {}).get("primary_key_candidates", []))
    pks_to = set(rep_to.get("profile", {}).get("primary_key_candidates", []))
    shared_pks = sorted(pks_from & pks_to)
    if not shared_pks:
        shared_pks = sorted(
            c for c in (set(cols_from.keys()) & set(cols_to.keys()))
            if cols_from[c].get("is_candidate_id") and cols_to[c].get("is_candidate_id")
        )

    record_comparison: dict[str, Any] = {"status": "skipped_no_stable_key", "key_column": None}
    if shared_pks:
        key_col = shared_pks[0]
        snap_from = f"{table_name}__v{from_version}"
        snap_to = f"{table_name}__v{to_version}"
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(duckdb_tool.database_path) as conn:
            existing_tbls = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
            if snap_from in existing_tbls and snap_to in existing_tbls:
                df_from = conn.execute(f'SELECT * FROM "{snap_from}"').fetchdf()
                df_to = conn.execute(f'SELECT * FROM "{snap_to}"').fetchdf()
                keys_from = set(df_from[key_col].dropna().astype(str))
                keys_to = set(df_to[key_col].dropna().astype(str))
                added_keys = sorted(keys_to - keys_from)
                removed_keys = sorted(keys_from - keys_to)
                shared_keys = keys_from & keys_to

                modified_count = 0
                common_cols = [c for c in df_from.columns if c in df_to.columns and c != key_col]
                if shared_keys and common_cols:
                    idx_from = (
                        df_from.assign(_k=df_from[key_col].astype(str))
                        .drop_duplicates(subset=["_k"], keep="first")
                        .set_index("_k")[common_cols]
                    )
                    idx_to = (
                        df_to.assign(_k=df_to[key_col].astype(str))
                        .drop_duplicates(subset=["_k"], keep="first")
                        .set_index("_k")[common_cols]
                    )
                    shared_list = list(shared_keys)
                    s_from = idx_from.loc[shared_list].astype(str)
                    s_to = idx_to.loc[shared_list].astype(str)
                    modified_count = int((s_from != s_to).any(axis=1).sum())

                record_comparison = {
                    "status": "completed",
                    "key_column": key_col,
                    "added_records": len(added_keys),
                    "removed_records": len(removed_keys),
                    "modified_records": modified_count,
                    "unchanged_records": max(0, len(shared_keys) - modified_count),
                    "added_keys_sample": added_keys[:10],
                    "removed_keys_sample": removed_keys[:10],
                }
            else:
                record_comparison = {"status": "skipped_missing_snapshot", "key_column": key_col}

    comp_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    report = {
        "comparison_id": comp_id,
        "table_name": table_name,
        "from_version": int(from_version),
        "to_version": int(to_version),
        "added_columns": added_columns,
        "removed_columns": removed_columns,
        "type_changes": type_changes,
        "quality_comparison": quality_comparison,
        "kpi_comparisons": kpi_comparisons,
        "record_comparison": record_comparison,
        "created_at": created_at,
    }

    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(duckdb_tool.database_path) as conn:
        ensure_version_tables(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO _version_comparisons (
                comparison_id, table_name, from_version, to_version, report, created_at
            ) VALUES (?, ?, ?, ?, ?::JSON, ?)
            """,
            [comp_id, table_name, int(from_version), int(to_version), json.dumps(report, default=str), created_at],
        )

    return report


def list_version_comparisons(duckdb_tool: Any, table_name: str, limit: int = 20) -> list[dict[str, Any]]:
    """Retrieve historical version comparison reports for a dataset."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(duckdb_tool.database_path) as conn:
        ensure_version_tables(conn)
        rows = conn.execute(
            "SELECT report FROM _version_comparisons WHERE table_name = ? ORDER BY created_at DESC LIMIT ?",
            [table_name, int(limit)],
        ).fetchall()
    return [json.loads(r[0]) if isinstance(r[0], str) else r[0] for r in rows]
