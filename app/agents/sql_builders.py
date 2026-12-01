"""Deterministic SQL builders for PlannerAgent fast-path queries."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.mcp.duckdb_tool import DuckDBTool


def is_identifier_col(col: str) -> bool:
    """Return True if column name represents an identifier rather than a business measure."""
    cl = col.lower().strip()
    return cl == "id" or cl.endswith("_id") or cl in ("orderid", "customerid", "productid", "userid", "recordid")


def match_column_phrase(phrase: str, cols: list[str]) -> str | None:
    """Match a natural-language column phrase (supporting singular/plural) to an actual column."""
    if not phrase or not cols:
        return None
    tokens = [phrase]
    if phrase.endswith("s") and len(phrase) > 3:
        tokens.append(phrase[:-1])
    for tok in tokens:
        for c in cols:
            if c.lower() == tok:
                return c
    for tok in tokens:
        for c in cols:
            if tok in c.lower() or c.lower() in tok:
                return c
    return None


def build_date_validity_plan(target_table: str, cols: list[str]) -> dict[str, Any] | None:
    """Build a read-only date validity check plan using IS NULL / TRY_CAST / CURRENT_TIMESTAMP."""
    date_col = next(
        (c for c in cols if any(k in c.lower() for k in ("date", "time", "created", "joined"))),
        None,
    )
    if not date_col:
        return None
    sql = (
        f'SELECT * FROM "{target_table}" '
        f'WHERE "{date_col}" IS NULL '
        f'OR TRY_CAST("{date_col}" AS TIMESTAMP) IS NULL '
        f'OR TRY_CAST("{date_col}" AS TIMESTAMP) > CURRENT_TIMESTAMP '
        f'LIMIT 500'
    )
    return {
        "intent": "date_validity_check",
        "tables": [target_table],
        "columns": cols,
        "joins": [],
        "is_aggregated": False,
        "sql_hint": sql,
    }


def build_standardization_plan(q_lower: str, target_table: str, cols: list[str]) -> dict[str, Any] | None:
    """Build an aggregated standardization check showing raw vs normalized values and row counts."""
    target_col = next(
        (
            c for c in cols
            if not is_identifier_col(c)
            and re.search(rf"\b{re.escape(c.lower())}\b", q_lower)
        ),
        next((c for c in cols if any(k in c.lower() for k in ("product", "status", "category", "region", "city", "name"))), None),
    )
    if not target_col:
        return None
    sql = (
        f'SELECT "{target_col}" AS raw_value, '
        f'LOWER(TRIM(CAST("{target_col}" AS VARCHAR))) AS normalized_value, '
        f'COUNT(*) AS row_count '
        f'FROM "{target_table}" '
        f'GROUP BY "{target_col}", LOWER(TRIM(CAST("{target_col}" AS VARCHAR))) '
        f'ORDER BY row_count DESC LIMIT 500'
    )
    return {
        "intent": "standardization_check",
        "tables": [target_table],
        "columns": ["raw_value", "normalized_value", "row_count"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_top_n_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    extract_limit_fn: Any,
) -> dict[str, Any] | None:
    """Deterministically plan 'top N <entity> by <metric>' queries."""
    m_top = re.search(
        r"\b(top|bottom|highest|lowest)\s+(?:(\d+)\s+)?([a-z0-9_ ]+?)\s+by\s+([a-z0-9_ ]+?)(?:\s+(?:in|from|of)\b|[?.!]|$)",
        q_lower,
    )
    if not m_top:
        return None
    direction_word = m_top.group(1)
    limit_n = int(m_top.group(2)) if m_top.group(2) else (extract_limit_fn(q_lower) or 5)
    dim_phrase = m_top.group(3).strip().replace(" ", "_")
    metric_phrase = m_top.group(4).strip().replace(" ", "_")

    group_col = match_column_phrase(dim_phrase, cols)
    metric_col = match_column_phrase(metric_phrase, [c for c in cols if not is_identifier_col(c)])
    if not group_col or not metric_col or group_col == metric_col:
        return None

    agg_fn = "AVG" if any(k in q_lower for k in ("average", "avg", "mean")) else "SUM"
    alias = f"{'avg' if agg_fn == 'AVG' else 'total'}_{metric_col}"
    order_dir = "ASC" if direction_word in ("bottom", "lowest") else "DESC"
    sql = (
        f'SELECT "{group_col}", {agg_fn}("{metric_col}") AS {alias} '
        f'FROM "{target_table}" '
        f'GROUP BY "{group_col}" '
        f'ORDER BY {alias} {order_dir} '
        f'LIMIT {limit_n}'
    )
    return {
        "intent": "ranking_top_n",
        "tables": [target_table],
        "columns": [group_col, alias],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_comparison_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
) -> dict[str, Any] | None:
    """Deterministically plan category comparison queries with COUNT(*), SUM, and AVG."""
    non_id_cols = [c for c in cols if not is_identifier_col(c)]
    num_keywords = ("revenue", "amount", "sales", "total", "profit", "salary", "value", "price", "cost")
    metric_col = next(
        (c for c in non_id_cols if re.search(rf"\b{re.escape(c.lower())}\b", q_lower)),
        next(
            (c for kw in num_keywords for c in non_id_cols if kw in c.lower()),
            None,
        ),
    )
    if not metric_col:
        return None

    cat_col = next(
        (c for c in non_id_cols if c != metric_col and re.search(rf"\b{re.escape(c.lower())}\b", q_lower)),
        next((c for c in non_id_cols if c != metric_col and any(k in c.lower() for k in ("status", "category", "type", "segment", "region"))), None),
    )
    if not cat_col:
        return None

    where_clause = ""
    m_vs = re.search(r"\b([a-z0-9_]+)\s+(?:vs\.?|versus|and)\s+([a-z0-9_]+)\b", q_lower)
    if m_vs and m_vs.group(1) not in ("compare", "between") and m_vs.group(2) not in ("orders", "records", "rows"):
        v1, v2 = m_vs.group(1), m_vs.group(2)
        where_clause = f" WHERE LOWER(TRIM(CAST(\"{cat_col}\" AS VARCHAR))) IN ('{v1}', '{v2}')"

    sql = (
        f'SELECT "{cat_col}", COUNT(*) AS order_count, '
        f'SUM("{metric_col}") AS total_{metric_col}, '
        f'AVG("{metric_col}") AS avg_{metric_col} '
        f'FROM "{target_table}"{where_clause} '
        f'GROUP BY "{cat_col}" '
        f'ORDER BY total_{metric_col} DESC'
    )
    return {
        "intent": "comparison",
        "tables": [target_table],
        "columns": [cat_col, "order_count", f"total_{metric_col}", f"avg_{metric_col}"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_anomaly_sql(
    target_table: str,
    cols: list[str],
    duckdb_tool: DuckDBTool | None = None,
) -> str | None:
    """Build comprehensive anomaly & suspicious record detection SQL."""
    if not cols:
        return None
    id_col = next((c for c in cols if is_identifier_col(c)), cols[0])

    col_types: dict[str, str] = {}
    if duckdb_tool is not None:
        try:
            with duckdb_tool._connect_read_only() as conn:
                for cname, ctype, *_ in conn.execute(f'DESCRIBE "{target_table}"').fetchall():
                    col_types[cname] = str(ctype).upper()
        except Exception:
            pass

    numeric_cols = [
        c for c in cols
        if not is_identifier_col(c)
        and (
            any(t in col_types.get(c, "") for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT"))
            or (not col_types and any(k in c.lower() for k in ("quantity", "qty", "revenue", "amount", "price", "discount", "total", "cost")))
        )
    ]

    conditions: list[str] = []
    for nc in numeric_cols:
        conditions.append(f'"{nc}" < 0')
    for c in cols:
        if not is_identifier_col(c):
            conditions.append(f'"{c}" IS NULL')
    status_col = next((c for c in cols if "status" in c.lower()), None)
    if status_col:
        conditions.append(f'LOWER(TRIM(CAST("{status_col}" AS VARCHAR))) NOT IN (\'completed\', \'refunded\')')
    conditions.append(
        f'"{id_col}" IN (SELECT "{id_col}" FROM "{target_table}" GROUP BY "{id_col}" HAVING COUNT(*) > 1)'
    )

    cte_parts: list[str] = []
    for nc in numeric_cols:
        cte_parts.append(f'AVG("{nc}") AS avg_{nc}, STDDEV_SAMP("{nc}") AS std_{nc}')
        conditions.append(f'ABS(("{nc}" - stats.avg_{nc}) / NULLIF(stats.std_{nc}, 0)) > 3')

    select_cols = ", ".join(f't."{c}"' for c in ([id_col] + [c for c in cols if c != id_col]))
    where_body = " OR ".join(
        cond.replace(f'"{id_col}"', f't."{id_col}"') if " IN (" not in cond else cond
        for cond in conditions
    )

    if cte_parts:
        return (
            f'WITH stats AS (SELECT {", ".join(cte_parts)} FROM "{target_table}") '
            f'SELECT {select_cols} FROM "{target_table}" AS t CROSS JOIN stats '
            f'WHERE {where_body} LIMIT 500'
        )
    return f'SELECT * FROM "{target_table}" WHERE {" OR ".join(conditions)} LIMIT 500'
