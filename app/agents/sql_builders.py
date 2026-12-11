"""Deterministic SQL builders for PlannerAgent fast-path queries."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.mcp.duckdb_tool import DuckDBTool


def is_identifier_col(col: str) -> bool:
    """Return True if column name represents an identifier rather than a business measure."""
    cl = col.lower().strip()
    return (
        cl == "id"
        or cl.endswith(("_id", "_key", "_code"))
        or cl in ("orderid", "customerid", "productid", "userid", "recordid", "transactionid")
    )


def classify_schema_columns(
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Classify table columns into identifiers, measures, datetimes, and dimensions."""
    from app.services.schema_profile import classify_column_role

    roles: dict[str, list[str]] = {
        "identifiers": [],
        "measures": [],
        "datetimes": [],
        "dimensions": [],
    }
    types_map = col_types or {}
    for c in cols:
        ctype = types_map.get(c, "")
        if ctype:
            role = classify_column_role(c, ctype)
        else:
            cl = c.lower()
            if is_identifier_col(c):
                role = "identifier"
            elif any(k in cl for k in ("date", "time", "timestamp", "created", "updated", "joined")):
                role = "datetime"
            elif any(k in cl for k in ("amount", "revenue", "price", "sales", "total", "cost", "profit", "salary", "qty", "quantity", "score", "rate", "balance", "units", "discount", "age")):
                role = "numerical_measure"
            else:
                role = "categorical_dimension"

        if role == "identifier":
            roles["identifiers"].append(c)
        elif role == "numerical_measure":
            roles["measures"].append(c)
        elif role == "datetime":
            roles["datetimes"].append(c)
        else:
            roles["dimensions"].append(c)
    return roles


_DIMENSION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "product": ("product", "item", "sku", "goods", "merchandise", "menu_item"),
    "location": ("location", "store", "branch", "region", "city", "area", "outlet", "channel"),
    "payment": ("payment_method", "payment", "pay_method", "payment_type"),
    "customer": ("customer", "client", "user", "buyer", "segment"),
    "category": ("category", "type", "class", "group"),
}

_MONETARY_KEYWORDS = (
    "total_spent", "total_amount", "revenue", "sales", "amount", "total", "price", "cost", "profit", "salary", "value", "mrr", "balance"
)
_QTY_KEYWORDS = ("quantity", "qty", "units", "count")


def _find_dimension_in_question(q_lower: str, dimensions: list[str]) -> str | None:
    """Find a categorical dimension column referenced directly or via common synonyms in the question."""
    for c in dimensions:
        if re.search(rf"\b{re.escape(c.lower().replace('_', ' '))}\b", q_lower) or re.search(rf"\b{re.escape(c.lower())}\b", q_lower):
            return c
    for _canon, syns in _DIMENSION_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(s)}\b", q_lower) for s in syns):
            for s in syns:
                for c in dimensions:
                    if s in c.lower():
                        return c
    return None


def _pick_measure_column(
    q_lower: str,
    measures: list[str],
    prefer_quantity: bool = False,
) -> str | None:
    """Select the most appropriate numerical measure column for the question."""
    if not measures:
        return None
    for c in measures:
        if re.search(rf"\b{re.escape(c.lower().replace('_', ' '))}\b", q_lower) or re.search(rf"\b{re.escape(c.lower())}\b", q_lower):
            return c
    if prefer_quantity:
        qty_col = next((c for kw in _QTY_KEYWORDS for c in measures if kw in c.lower()), None)
        if qty_col:
            return qty_col
    mon_col = next((c for kw in _MONETARY_KEYWORDS for c in measures if kw in c.lower()), None)
    return mon_col or measures[0]


def build_percentage_share_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build SQL for percentage/share/proportion breakdown across a categorical dimension."""
    if not any(k in q_lower for k in ("percentage", "percent", "% of", "share of", "proportion")):
        return None
    classified = classify_schema_columns(cols, col_types)
    dim_col = _find_dimension_in_question(q_lower, classified["dimensions"])
    if not dim_col:
        return None
    id_col = classified["identifiers"][0] if classified["identifiers"] else None
    count_expr = f'COUNT("{id_col}")' if id_col else "COUNT(*)"
    sql = (
        f'SELECT "{dim_col}", '
        f"{count_expr} AS record_count, "
        f"ROUND(100.0 * {count_expr} / SUM({count_expr}) OVER (), 2) AS percentage "
        f'FROM "{target_table}" '
        f'GROUP BY "{dim_col}" '
        f"ORDER BY record_count DESC LIMIT 100"
    )
    return {
        "intent": "percentage_breakdown",
        "tables": [target_table],
        "columns": [dim_col, "record_count", "percentage"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_time_series_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build SQL for monthly/weekly/yearly/daily time-series aggregation."""
    is_time_q = any(
        k in q_lower
        for k in ("monthly", "weekly", "yearly", "daily", "quarterly", "by month", "by year", "by week", "over time", "trend")
    )
    if not is_time_q:
        return None
    classified = classify_schema_columns(cols, col_types)
    if not classified["datetimes"]:
        return None
    date_col = classified["datetimes"][0]

    granularity = "month"
    if any(k in q_lower for k in ("weekly", "by week")):
        granularity = "week"
    elif any(k in q_lower for k in ("yearly", "annual", "by year")):
        granularity = "year"
    elif any(k in q_lower for k in ("quarterly", "by quarter")):
        granularity = "quarter"
    elif any(k in q_lower for k in ("daily", "by day")):
        granularity = "day"

    types_map = col_types or {}
    dtype_upper = str(types_map.get(date_col, "")).upper()
    if any(t in dtype_upper for t in ("DATE", "TIMESTAMP")):
        date_expr = f'DATE_TRUNC(\'{granularity}\', "{date_col}")'
        where_clause = f'WHERE "{date_col}" IS NOT NULL'
    else:
        date_expr = f'DATE_TRUNC(\'{granularity}\', TRY_CAST("{date_col}" AS TIMESTAMP))'
        where_clause = f'WHERE TRY_CAST("{date_col}" AS TIMESTAMP) IS NOT NULL'

    wants_count = any(k in q_lower for k in ("how many", "count", "number of transactions", "number of orders")) and not any(
        k in q_lower for k in ("revenue", "sales", "amount", "spent", "total", "average", "avg")
    )
    id_col = classified["identifiers"][0] if classified["identifiers"] else None
    measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "units" in q_lower))

    if wants_count or not measure_col:
        count_expr = f'COUNT("{id_col}")' if id_col else "COUNT(*)"
        sql = (
            f"SELECT {date_expr} AS period, {count_expr} AS record_count "
            f'FROM "{target_table}" {where_clause} '
            f"GROUP BY period ORDER BY period ASC LIMIT 100"
        )
        out_cols = ["period", "record_count"]
    else:
        agg_fn = "AVG" if any(k in q_lower for k in ("average", "avg", "mean")) else "SUM"
        alias = f"{agg_fn.lower()}_{measure_col}"
        sql = (
            f"SELECT {date_expr} AS period, {agg_fn}(\"{measure_col}\") AS {alias}, COUNT(*) AS record_count "
            f'FROM "{target_table}" {where_clause} '
            f"GROUP BY period ORDER BY period ASC LIMIT 100"
        )
        out_cols = ["period", alias, "record_count"]

    return {
        "intent": "time_comparison",
        "tables": [target_table],
        "columns": out_cols,
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_analytical_aggregation_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Handle schema-aware distinct counts, grouped counts, revenue/quantity rankings, and average value queries."""
    classified = classify_schema_columns(cols, col_types)
    id_col = classified["identifiers"][0] if classified["identifiers"] else None
    dim_col = _find_dimension_in_question(q_lower, classified["dimensions"])

    # 1. Distinct count: "how many unique/distinct <col>"
    if any(k in q_lower for k in ("unique", "distinct")):
        target_col = _find_dimension_in_question(q_lower, classified["dimensions"] + classified["identifiers"])
        if not target_col and id_col:
            target_col = id_col
        if target_col and not dim_col or (target_col and target_col == dim_col and " by " not in q_lower and " each " not in q_lower):
            sql = f'SELECT COUNT(DISTINCT "{target_col}") AS unique_{target_col} FROM "{target_table}"'
            return {
                "intent": "aggregation",
                "tables": [target_table],
                "columns": [f"unique_{target_col}"],
                "joins": [],
                "is_aggregated": True,
                "sql_hint": sql,
            }

    # 2. Which <dim> has the highest/most number of transactions/orders/records?
    wants_tx_count = any(
        k in q_lower
        for k in ("number of transactions", "number of orders", "most transactions", "highest transactions", "most orders", "transaction count")
    )
    if dim_col and wants_tx_count:
        count_expr = f'COUNT("{id_col}")' if id_col else "COUNT(*)"
        sql = (
            f'SELECT "{dim_col}", {count_expr} AS transaction_count '
            f'FROM "{target_table}" '
            f'GROUP BY "{dim_col}" '
            f"ORDER BY transaction_count DESC LIMIT 10"
        )
        return {
            "intent": "ranking_top_n",
            "tables": [target_table],
            "columns": [dim_col, "transaction_count"],
            "joins": [],
            "is_aggregated": True,
            "sql_hint": sql,
        }

    # 3. Which <dim> generates the most revenue / sells the most?
    if dim_col and any(k in q_lower for k in ("most revenue", "highest revenue", "most sales", "generates the most", "sells the most", "best selling", "top selling")):
        prefer_qty = any(k in q_lower for k in ("sells the most", "best selling", "top selling", "most units", "most quantity"))
        measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=prefer_qty)
        if measure_col:
            alias = f"total_{measure_col}"
            sql = (
                f'SELECT "{dim_col}", SUM("{measure_col}") AS {alias} '
                f'FROM "{target_table}" '
                f'GROUP BY "{dim_col}" '
                f"ORDER BY {alias} DESC LIMIT 10"
            )
            return {
                "intent": "ranking_top_n",
                "tables": [target_table],
                "columns": [dim_col, alias],
                "joins": [],
                "is_aggregated": True,
                "sql_hint": sql,
            }

    # 4. "What is the average transaction value / order value / spend?"
    if any(k in q_lower for k in ("average", "avg", "mean")) and " by " not in q_lower and not dim_col:
        measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "qty" in q_lower))
        if measure_col:
            alias = f"avg_{measure_col}"
            sql = f'SELECT AVG("{measure_col}") AS {alias} FROM "{target_table}"'
            return {
                "intent": "aggregation",
                "tables": [target_table],
                "columns": [alias],
                "joins": [],
                "is_aggregated": True,
                "sql_hint": sql,
            }

    return None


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
