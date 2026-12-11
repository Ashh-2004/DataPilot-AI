"""Rich schema profiling for uploaded tables.

Builds per-column statistics (null%, distinct count, min/max, sample values)
injected into the LLM prompts so the model knows exactly what data exists.
"""

import logging
import re
from datetime import date, datetime
from typing import Any

import duckdb
import pandas as pd

LOGGER = logging.getLogger(__name__)

# Maximum distinct values to enumerate for low-cardinality text columns
LOW_CARDINALITY_THRESHOLD = 20
SAMPLE_VALUES_COUNT = 5
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)


def _batch_column_stats(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_info: list[tuple[Any, ...]],
    row_count: int,
) -> dict[str, dict[str, Any]]:
    """Compute null_pct, distinct_count, and numeric summary stats across all columns in 1-2 batched scans."""
    if row_count == 0 or not col_info:
        return {}

    batched: dict[str, dict[str, Any]] = {}
    null_distinct_exprs: list[str] = []
    numeric_cols: list[str] = []
    numeric_exprs: list[str] = []

    for col_name, col_type, *_ in col_info:
        quoted = f'"{col_name}"'
        null_distinct_exprs.append(
            f"ROUND(100.0 * SUM(CASE WHEN {quoted} IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1)"
        )
        null_distinct_exprs.append(f"COUNT(DISTINCT {quoted})")
        upper_type = str(col_type).upper()
        if any(t in upper_type for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT")):
            numeric_cols.append(col_name)
            numeric_exprs.extend([
                f"MIN({quoted})",
                f"MAX({quoted})",
                f"AVG({quoted})",
                f"MEDIAN({quoted})",
                f"COALESCE(STDDEV_SAMP({quoted}), 0)",
                f"QUANTILE_CONT({quoted}, 0.25)",
                f"QUANTILE_CONT({quoted}, 0.75)",
            ])

    try:
        nd_row = conn.execute(f'SELECT {", ".join(null_distinct_exprs)} FROM "{table_name}"').fetchone()
        if nd_row:
            for idx, (col_name, *_) in enumerate(col_info):
                batched[col_name] = {
                    "null_pct": float(nd_row[2 * idx] or 0),
                    "distinct_count": int(nd_row[2 * idx + 1] or 0),
                }
    except Exception:
        LOGGER.debug("Batched null/distinct stats fallback for %s", table_name, exc_info=True)
        return {}

    if numeric_exprs:
        try:
            num_row = conn.execute(f'SELECT {", ".join(numeric_exprs)} FROM "{table_name}"').fetchone()
            if num_row:
                for idx, col_name in enumerate(numeric_cols):
                    base = idx * 7
                    if num_row[base] is not None:
                        batched[col_name]["numeric_stats"] = (
                            num_row[base],
                            num_row[base + 1],
                            num_row[base + 2],
                            num_row[base + 3],
                            num_row[base + 4],
                            num_row[base + 5],
                            num_row[base + 6],
                        )
        except Exception:
            LOGGER.debug("Batched numeric stats fallback for %s", table_name, exc_info=True)

    return batched


def build_schema_profile(database_path: str, table_name: str) -> dict[str, Any]:
    """Generate a rich profile for a single DuckDB table.

    Returns
    -------
    dict with keys: table_name, row_count, columns (list of column profiles), correlations.
    Each column profile has: name, type, null_pct, distinct_count, min, max,
    mean, median, std, p25, p75, sample_values, top_5, is_candidate_id, is_constant.
    """
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
        col_info = conn.execute(f'DESCRIBE "{table_name}"').fetchall()
        batched_stats = _batch_column_stats(conn, table_name, col_info, row_count)

        columns: list[dict[str, Any]] = []
        for col_name, col_type, *_ in col_info:
            profile = _profile_column(
                conn,
                table_name,
                col_name,
                col_type,
                row_count,
                precomputed=batched_stats.get(col_name),
            )
            columns.append(profile)

        correlations = _compute_numeric_correlations(conn, table_name, columns)
        duplicate_rows = 0
        if row_count > 0:
            try:
                distinct_rows = conn.execute(
                    f'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "{table_name}")'
                ).fetchone()[0]
                duplicate_rows = max(0, int(row_count) - int(distinct_rows or 0))
            except Exception:
                duplicate_rows = 0

    return {
        "table_name": table_name,
        "row_count": row_count,
        "duplicate_rows": duplicate_rows,
        "columns": columns,
        "datetime_cols": [c["name"] for c in columns if c.get("is_datetime")],
        "correlations": correlations,
        "primary_key_candidates": [c["name"] for c in columns if c.get("is_primary_key_candidate")],
        "foreign_key_candidates": [c["name"] for c in columns if c.get("is_foreign_key_candidate")],
        "kpi_candidates": [c["name"] for c in columns if c.get("is_kpi_candidate")],
    }


def classify_column_role(
    col_name: str,
    col_type: str,
    is_candidate_id: bool = False,
) -> str:
    """Classify a column into identifier, numerical_measure, datetime, or categorical_dimension."""
    col_lower = str(col_name).lower().strip()
    upper_type = str(col_type).upper()
    is_id_name = (
        col_lower == "id"
        or col_lower.endswith(("_id", "_key", "_code"))
        or col_lower in {"orderid", "customerid", "productid", "userid", "recordid", "transactionid"}
    )
    is_numeric = any(
        t in upper_type
        for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "REAL")
    )
    is_date = any(t in upper_type for t in ("DATE", "TIMESTAMP", "TIME"))

    if is_id_name or (is_candidate_id and not is_numeric and not is_date):
        return "identifier"
    if is_date:
        return "datetime"
    if is_numeric:
        return "numerical_measure"
    return "categorical_dimension"


def profile_to_prompt_text(profile: dict[str, Any]) -> str:
    """Render a schema profile as compact text for injection into LLM prompts."""
    from app.services.agent_security import sanitize_untrusted_data

    lines: list[str] = []
    lines.append(f"Table: {profile['table_name']} ({profile['row_count']} rows)")
    for col in profile["columns"]:
        role = col.get("semantic_role") or classify_column_role(
            col["name"], col["type"], bool(col.get("is_candidate_id"))
        )
        parts = [f"  {col['name']} ({col['type']}, {role})"]
        parts.append(f"null={col['null_pct']:.0f}%")
        parts.append(f"distinct={col['distinct_count']}")
        if col.get("min") is not None:
            parts.append(f"range=[{col['min']}..{col['max']}]")
        if col.get("mean") is not None:
            parts.append(f"mean={col['mean']}")
        if col.get("sample_values"):
            safe_examples = sanitize_untrusted_data(
                col["sample_values"][:SAMPLE_VALUES_COUNT],
                max_cell_chars=60,
                max_rows=SAMPLE_VALUES_COUNT,
                max_total_chars=300,
            ).replace("\n", " ")
            parts.append(f"examples={safe_examples}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def all_tables_prompt_text(database_path: str, exclude_raw: bool = True) -> str:
    """Build prompt text covering all user tables in the database."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]

    if not tables:
        return "No tables are loaded."

    profiles: list[str] = []
    for table in tables:
        if table.startswith("_") or (exclude_raw and table.endswith("__raw")) or "__v" in table:
            continue
        try:
            profile = build_schema_profile(database_path, table)
            profiles.append(profile_to_prompt_text(profile))
        except Exception:
            LOGGER.warning("Failed to profile table %s", table, exc_info=True)
    return "\n\n".join(profiles) if profiles else "No tables are loaded."


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _profile_column(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    col_name: str,
    col_type: str,
    total_rows: int,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the profile dict for a single column."""
    profile: dict[str, Any] = {
        "name": col_name,
        "type": col_type,
        "null_pct": 0.0,
        "distinct_count": 0,
        "min": None,
        "max": None,
        "mean": None,
        "median": None,
        "std": None,
        "p25": None,
        "p75": None,
        "sample_values": [],
        "top_5": [],
        "is_candidate_id": False,
        "is_primary_key_candidate": False,
        "is_foreign_key_candidate": False,
        "is_kpi_candidate": False,
        "is_datetime": False,
        "is_constant": False,
    }
    if total_rows == 0:
        return profile

    quoted = f'"{col_name}"'
    if precomputed and "null_pct" in precomputed and "distinct_count" in precomputed:
        profile["null_pct"] = float(precomputed["null_pct"])
        profile["distinct_count"] = int(precomputed["distinct_count"])
    else:
        stats = conn.execute(
            f"SELECT "
            f"  ROUND(100.0 * SUM(CASE WHEN {quoted} IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1) AS null_pct, "
            f"  COUNT(DISTINCT {quoted}) AS distinct_count "
            f'FROM "{table}"'
        ).fetchone()
        profile["null_pct"] = float(stats[0] or 0)
        profile["distinct_count"] = int(stats[1] or 0)

    # Candidate ID, Primary Key, Foreign Key, and Constant flags
    profile["is_constant"] = profile["distinct_count"] <= 1
    col_lower = col_name.lower().strip()
    is_key_named = col_lower == "id" or col_lower.endswith(("_id", "_key", "_code"))
    if total_rows > 0:
        profile["is_candidate_id"] = (profile["distinct_count"] / total_rows) >= 0.95
        profile["is_primary_key_candidate"] = (
            profile["null_pct"] == 0.0
            and profile["distinct_count"] == total_rows
            and (is_key_named or total_rows >= 2)
        )
        profile["is_foreign_key_candidate"] = bool(
            is_key_named and not profile["is_primary_key_candidate"]
        )

    upper_type = col_type.upper()
    is_numeric = any(t in upper_type for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT"))
    is_date = any(t in upper_type for t in ("DATE", "TIMESTAMP", "TIME"))
    if not is_date and not is_numeric:
        try:
            iso_samples = conn.execute(
                f'SELECT DISTINCT CAST({quoted} AS VARCHAR) FROM "{table}" WHERE {quoted} IS NOT NULL LIMIT 25'
            ).fetchall()
            non_empty = [str(r[0]).strip() for r in iso_samples if r[0] is not None and str(r[0]).strip()]
            if non_empty:
                iso_hits = sum(1 for v in non_empty if _ISO_DATETIME_RE.match(v))
                if iso_hits / len(non_empty) >= 0.5:
                    is_date = True
        except Exception:
            pass
    profile["is_datetime"] = bool(is_date)
    profile["semantic_role"] = classify_column_role(
        col_name,
        "TIMESTAMP" if (is_date and not any(t in upper_type for t in ("DATE", "TIMESTAMP", "TIME"))) else col_type,
        bool(profile.get("is_candidate_id")),
    )
    kpi_keywords = ("amount", "revenue", "price", "sales", "total", "cost", "profit", "salary", "qty", "quantity", "score", "rate", "balance")
    profile["is_kpi_candidate"] = bool(
        is_numeric and not is_key_named and (any(k in col_lower for k in kpi_keywords) or not profile["is_primary_key_candidate"])
    )

    if is_numeric:
        try:
            row = (
                precomputed.get("numeric_stats")
                if precomputed and precomputed.get("numeric_stats") is not None
                else conn.execute(
                    f'SELECT '
                    f'  MIN({quoted}), MAX({quoted}), '
                    f'  AVG({quoted}), MEDIAN({quoted}), '
                    f'  COALESCE(STDDEV_SAMP({quoted}), 0), '
                    f'  QUANTILE_CONT({quoted}, 0.25), '
                    f'  QUANTILE_CONT({quoted}, 0.75) '
                    f'FROM "{table}" WHERE {quoted} IS NOT NULL'
                ).fetchone()
            )
            if row and row[0] is not None:
                profile["min"] = _safe_value(row[0])
                profile["max"] = _safe_value(row[1])
                profile["mean"] = round(float(row[2]), 4) if row[2] is not None else None
                profile["median"] = _safe_value(row[3])
                profile["std"] = round(float(row[4]), 4) if row[4] is not None else None
                profile["p25"] = _safe_value(row[5])
                profile["p75"] = _safe_value(row[6])
        except Exception:
            pass
    elif is_date:
        try:
            minmax = conn.execute(
                f'SELECT MIN({quoted}), MAX({quoted}) FROM "{table}" WHERE {quoted} IS NOT NULL'
            ).fetchone()
            if minmax:
                profile["min"] = _safe_value(minmax[0])
                profile["max"] = _safe_value(minmax[1])
        except Exception:
            pass

    # Top-5 values with counts for categorical / non-numeric columns
    if not is_numeric:
        try:
            top_rows = conn.execute(
                f'SELECT {quoted}, COUNT(*) FROM "{table}" WHERE {quoted} IS NOT NULL GROUP BY {quoted} ORDER BY COUNT(*) DESC, {quoted} ASC LIMIT 5'
            ).fetchall()
            profile["top_5"] = [{"value": _safe_value(r[0]), "count": int(r[1])} for r in top_rows]
        except Exception:
            pass

    # Sample values
    if profile["distinct_count"] <= LOW_CARDINALITY_THRESHOLD and profile["distinct_count"] > 0:
        try:
            rows = conn.execute(
                f'SELECT DISTINCT {quoted} FROM "{table}" WHERE {quoted} IS NOT NULL ORDER BY {quoted} LIMIT {LOW_CARDINALITY_THRESHOLD}'
            ).fetchall()
            profile["sample_values"] = [_safe_value(r[0]) for r in rows]
        except Exception:
            pass
    elif profile["distinct_count"] > LOW_CARDINALITY_THRESHOLD:
        try:
            rows = conn.execute(
                f'SELECT DISTINCT {quoted} FROM "{table}" WHERE {quoted} IS NOT NULL LIMIT {SAMPLE_VALUES_COUNT}'
            ).fetchall()
            profile["sample_values"] = [_safe_value(r[0]) for r in rows]
        except Exception:
            pass

    return profile


def _compute_numeric_correlations(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    columns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute top-10 numeric correlations ordered by absolute correlation value."""
    numeric_cols = [
        c["name"] for c in columns
        if any(t in c["type"].upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "HUGEINT"))
    ]
    if len(numeric_cols) < 2:
        return []

    corrs: list[dict[str, Any]] = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col1, col2 = numeric_cols[i], numeric_cols[j]
            try:
                val = conn.execute(
                    f'SELECT CORR("{col1}", "{col2}") FROM "{table_name}"'
                ).fetchone()[0]
                if val is not None and not (isinstance(val, float) and pd.isna(val)):
                    c_val = float(val)
                    corrs.append({
                        "col1": col1,
                        "col2": col2,
                        "correlation": round(c_val, 4),
                        "abs_correlation": round(abs(c_val), 4),
                    })
            except Exception:
                pass

    corrs.sort(key=lambda x: x["abs_correlation"], reverse=True)
    for item in corrs:
        item.pop("abs_correlation", None)
    return corrs[:10]


def _safe_value(val: Any) -> Any:
    """Convert DuckDB return values to JSON-safe types."""
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    if hasattr(val, "item"):  # numpy scalar
        return val.item()
    return val

