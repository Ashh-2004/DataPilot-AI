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

    # 4a. Combined KPI summary ("total revenue, transaction count, and average transaction value")
    wants_total = any(k in q_lower for k in ("total revenue", "total sales", "total spent", "total amount", "sum of"))
    wants_count = any(k in q_lower for k in ("transaction count", "order count", "record count", "number of transactions", "number of orders", "how many"))
    wants_avg = any(k in q_lower for k in ("average", "avg", "mean"))
    if (int(wants_total) + int(wants_count) + int(wants_avg)) >= 2 and " by " not in q_lower and not dim_col:
        measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "qty" in q_lower))
        if measure_col:
            sel_parts: list[str] = []
            out_cols: list[str] = []
            if wants_count:
                sel_parts.append("COUNT(*) AS transaction_count")
                out_cols.append("transaction_count")
            if wants_total:
                sel_parts.append(f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_{measure_col}')
                out_cols.append(f"total_{measure_col}")
            if wants_avg:
                sel_parts.append(f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_{measure_col}')
                out_cols.append(f"avg_{measure_col}")
            sql = f'SELECT {", ".join(sel_parts)} FROM "{target_table}"'
            return {
                "intent": "aggregation",
                "tables": [target_table],
                "columns": out_cols,
                "joins": [],
                "is_aggregated": True,
                "sql_hint": sql,
            }

    # 4b. "What is the average transaction value / order value / spend?"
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


def build_descriptive_stats_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build a multi-metric descriptive statistics + skewness SQL query across all numeric columns."""
    stat_keywords = (
        "count", "mean", "median", "min", "max", "standard deviation", "stddev",
        "std", "skew", "skewness", "distribution", "variance", "quartile",
    )
    stat_hits = sum(1 for kw in stat_keywords if re.search(rf"\b{re.escape(kw)}\b", q_lower))
    wants_summary = any(
        phrase in q_lower
        for phrase in ("descriptive stat", "summary stat", "numeric metric", "key numeric", "key metric", "summarize the key")
    )
    if not (wants_summary or stat_hits >= 2):
        return None
    if any(k in q_lower for k in (" where ", " join ", " by ", " each ", " group by ")):
        return None

    classified = classify_schema_columns(cols, col_types)
    numeric_type_tokens = ("INT", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL")
    if col_types:
        measures = [
            c for c in classified["measures"]
            if any(t in str(col_types.get(c, "")).upper() for t in numeric_type_tokens)
        ]
    else:
        measures = list(classified["measures"])

    if not measures:
        return None

    select_parts: list[str] = []
    for col in measures[:12]:
        safe_label = col.replace("'", "''")
        select_parts.append(
            f"SELECT MIN('{safe_label}') AS metric, "
            f'COUNT("{col}") AS non_null_count, '
            f'ROUND(AVG(CAST("{col}" AS DOUBLE)), 4) AS mean, '
            f'ROUND(MEDIAN(CAST("{col}" AS DOUBLE)), 4) AS median, '
            f'ROUND(MIN(CAST("{col}" AS DOUBLE)), 4) AS min_val, '
            f'ROUND(MAX(CAST("{col}" AS DOUBLE)), 4) AS max_val, '
            f'ROUND(STDDEV_SAMP(CAST("{col}" AS DOUBLE)), 4) AS std_dev, '
            f'ROUND(SKEWNESS(CAST("{col}" AS DOUBLE)), 4) AS skewness '
            f'FROM "{target_table}"'
        )

    sql = "\nUNION ALL\n".join(select_parts)
    return {
        "intent": "descriptive_stats",
        "tables": [target_table],
        "columns": ["metric", "non_null_count", "mean", "median", "min_val", "max_val", "std_dev", "skewness"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def match_column_phrase(phrase: str, cols: list[str], col_types: dict[str, str] | None = None) -> str | None:
    """Match a natural-language column phrase (supporting singular/plural and metric/dimension synonyms) to an actual column."""
    if not phrase or not cols:
        return None
    norm_phrase = phrase.strip().lower().replace(" ", "_")
    tokens = [norm_phrase]
    if norm_phrase.endswith("s") and len(norm_phrase) > 3:
        tokens.append(norm_phrase[:-1])
    for tok in tokens:
        for c in cols:
            if c.lower() == tok:
                return c
    for tok in tokens:
        for c in cols:
            if tok in c.lower() or c.lower() in tok:
                return c

    # Semantic synonym fallback
    classified = classify_schema_columns(cols, col_types)
    phrase_spaces = norm_phrase.replace("_", " ")
    if any(k in phrase_spaces for k in ("revenue", "sales", "spend", "spent", "amount", "gross", "income", "value", "price", "cost", "profit")):
        picked = _pick_measure_column(phrase_spaces, classified["measures"], prefer_quantity=False)
        if picked:
            return picked
    if any(k in phrase_spaces for k in ("quantity", "qty", "units", "volume")):
        picked = _pick_measure_column(phrase_spaces, classified["measures"], prefer_quantity=True)
        if picked:
            return picked
    dim_match = _find_dimension_in_question(phrase_spaces, classified["dimensions"])
    if dim_match:
        return dim_match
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
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Deterministically plan 'top N' / 'bottom N' / combined 'top N and bottom N' queries."""
    classified = classify_schema_columns(cols, col_types)
    non_id_cols = [c for c in cols if not is_identifier_col(c)]
    id_col = classified["identifiers"][0] if classified["identifiers"] else None

    # 1. Combined Top-N and Bottom-N (e.g. "Show the top 10 and bottom 10 items by total revenue")
    m_both = re.search(
        r"\b(?:top|highest)\s+(?:(\d+)\s+)?and\s+(?:bottom|lowest)\s+(?:(\d+)\s+)?([a-z0-9_ ]+?)\s+by\s+([a-z0-9_ ]+?)(?:\s+(?:in|from|of)\b|[?.!]|$)",
        q_lower,
    )
    if m_both:
        top_n = int(m_both.group(1)) if m_both.group(1) else (extract_limit_fn(q_lower) or 10)
        bottom_n = int(m_both.group(2)) if m_both.group(2) else top_n
        dim_phrase = m_both.group(3).strip().replace(" ", "_")
        metric_phrase = m_both.group(4).strip().replace(" ", "_")

        metric_col = match_column_phrase(metric_phrase, non_id_cols, col_types=col_types)
        if not metric_col:
            return None

        # Record-level ranking if user asks for records/rows/transactions
        if dim_phrase in ("record", "records", "row", "rows", "transaction", "transactions", "entry", "entries"):
            tie_col = id_col or metric_col
            sel_cols = ", ".join(f'"{c}"' for c in cols[:8])
            sql = (
                f'WITH top_n AS (SELECT \'Top {top_n}\' AS rank_group, {sel_cols} FROM "{target_table}" '
                f'WHERE "{metric_col}" IS NOT NULL ORDER BY "{metric_col}" DESC, "{tie_col}" ASC LIMIT {top_n}), '
                f'bottom_n AS (SELECT \'Bottom {bottom_n}\' AS rank_group, {sel_cols} FROM "{target_table}" '
                f'WHERE "{metric_col}" IS NOT NULL ORDER BY "{metric_col}" ASC, "{tie_col}" ASC LIMIT {bottom_n}) '
                f'SELECT * FROM top_n UNION ALL SELECT * FROM bottom_n'
            )
            return {
                "intent": "ranking_top_bottom",
                "tables": [target_table],
                "columns": ["rank_group"] + cols[:8],
                "joins": [],
                "is_aggregated": False,
                "sql_hint": sql,
            }

        group_col = match_column_phrase(dim_phrase, cols, col_types=col_types)
        if not group_col or group_col == metric_col:
            return None

        agg_fn = "AVG" if any(k in q_lower for k in ("average", "avg", "mean")) else "SUM"
        alias = f"{'avg' if agg_fn == 'AVG' else 'total'}_{metric_col}"
        sql = (
            f'WITH top_n AS ('
            f'SELECT \'Top {top_n}\' AS rank_group, COALESCE(CAST("{group_col}" AS VARCHAR), \'Unknown / NULL\') AS "{group_col}", '
            f'{agg_fn}("{metric_col}") AS {alias}, COUNT(*) AS record_count '
            f'FROM "{target_table}" WHERE "{metric_col}" IS NOT NULL '
            f'GROUP BY 2 ORDER BY {alias} DESC, "{group_col}" ASC LIMIT {top_n}'
            f'), bottom_n AS ('
            f'SELECT \'Bottom {bottom_n}\' AS rank_group, COALESCE(CAST("{group_col}" AS VARCHAR), \'Unknown / NULL\') AS "{group_col}", '
            f'{agg_fn}("{metric_col}") AS {alias}, COUNT(*) AS record_count '
            f'FROM "{target_table}" WHERE "{metric_col}" IS NOT NULL '
            f'GROUP BY 2 ORDER BY {alias} ASC, "{group_col}" ASC LIMIT {bottom_n}'
            f') SELECT * FROM top_n UNION ALL SELECT * FROM bottom_n'
        )
        return {
            "intent": "ranking_top_bottom",
            "tables": [target_table],
            "columns": ["rank_group", group_col, alias, "record_count"],
            "joins": [],
            "is_aggregated": True,
            "sql_hint": sql,
        }

    # 2. Single Top-N or Bottom-N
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

    group_col = match_column_phrase(dim_phrase, cols, col_types=col_types)
    metric_col = match_column_phrase(metric_phrase, non_id_cols, col_types=col_types)
    if not group_col or not metric_col or group_col == metric_col:
        return None

    agg_fn = "AVG" if any(k in q_lower for k in ("average", "avg", "mean")) else "SUM"
    alias = f"{'avg' if agg_fn == 'AVG' else 'total'}_{metric_col}"
    order_dir = "ASC" if direction_word in ("bottom", "lowest") else "DESC"
    sql = (
        f'SELECT COALESCE(CAST("{group_col}" AS VARCHAR), \'Unknown / NULL\') AS "{group_col}", '
        f'{agg_fn}("{metric_col}") AS {alias}, COUNT(*) AS record_count '
        f'FROM "{target_table}" WHERE "{metric_col}" IS NOT NULL '
        f'GROUP BY 1 '
        f'ORDER BY {alias} {order_dir}, "{group_col}" ASC '
        f'LIMIT {limit_n}'
    )
    return {
        "intent": "ranking_bottom_n" if order_dir == "ASC" else "ranking_top_n",
        "tables": [target_table],
        "columns": [group_col, alias, "record_count"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_categorical_breakdown_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build SQL for categorical grouping/breakdown queries (e.g. 'Break down revenue and transaction count by payment method')."""
    is_breakdown = any(
        k in q_lower
        for k in ("break down", "breakdown", "grouped by", "group by", "by payment", "by item", "by location", "by category", "per ")
    ) or bool(re.search(r"\bby\s+[a-z0-9_ ]+$", q_lower))
    if not is_breakdown:
        return None
    if any(k in q_lower for k in ("monthly", "weekly", "yearly", "daily", "quarterly", "by month", "by year", "by week", "over time")):
        return None

    classified = classify_schema_columns(cols, col_types)
    dim_col = _find_dimension_in_question(q_lower, classified["dimensions"])
    if not dim_col:
        m_by = re.search(r"\b(?:by|per)\s+([a-z0-9_ ]+?)(?:[?.!]|$)", q_lower)
        if m_by:
            dim_col = match_column_phrase(m_by.group(1), classified["dimensions"], col_types=col_types)
    if not dim_col:
        return None

    measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "units" in q_lower))
    select_parts = [
        f'COALESCE(CAST("{dim_col}" AS VARCHAR), \'Unknown / NULL\') AS "{dim_col}"',
        "COUNT(*) AS transaction_count",
    ]
    out_cols = [dim_col, "transaction_count"]
    order_col = "transaction_count"

    if measure_col:
        select_parts.append(f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_{measure_col}')
        select_parts.append(f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_{measure_col}')
        out_cols.extend([f"total_{measure_col}", f"avg_{measure_col}"])
        order_col = f"total_{measure_col}"

    sql = (
        f'SELECT {", ".join(select_parts)} '
        f'FROM "{target_table}" '
        f'GROUP BY 1 '
        f'ORDER BY {order_col} DESC, "{dim_col}" ASC'
    )
    return {
        "intent": "categorical_grouping",
        "tables": [target_table],
        "columns": out_cols,
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_multi_insight_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build a multi-faceted analytical query returning overall, dimensional, and temporal facts for 5-insight synthesis."""
    wants_insights = any(
        k in q_lower
        for k in (
            "most important insights",
            "five insights",
            "5 insights",
            "top insights",
            "key insights",
            "insights and recommend",
            "summarize the 5",
        )
    )
    if not wants_insights:
        return None

    classified = classify_schema_columns(cols, col_types)
    measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=False)
    dims = classified["dimensions"][:3]
    date_col = classified["datetimes"][0] if classified["datetimes"] else None

    if not measure_col:
        return None

    parts: list[str] = [
        f"SELECT MIN('overall') AS insight_area, MIN('all_records') AS segment, "
        f'COUNT(*) AS record_count, '
        f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_value, '
        f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_value '
        f'FROM "{target_table}"'
    ]
    for dim in dims:
        safe_dim = dim.replace("'", "''")
        parts.append(
            f"(SELECT MIN('{safe_dim}_top') AS insight_area, "
            f'COALESCE(CAST("{dim}" AS VARCHAR), \'Unknown / NULL\') AS segment, '
            f'COUNT(*) AS record_count, '
            f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_value, '
            f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_value '
            f'FROM "{target_table}" GROUP BY 2 ORDER BY total_value DESC NULLS LAST LIMIT 3)'
        )
    if date_col:
        types_map = col_types or {}
        dtype_upper = str(types_map.get(date_col, "")).upper()
        d_expr = (
            f'STRFTIME(DATE_TRUNC(\'month\', "{date_col}"), \'%Y-%m\')'
            if any(t in dtype_upper for t in ("DATE", "TIMESTAMP"))
            else f'STRFTIME(DATE_TRUNC(\'month\', TRY_CAST("{date_col}" AS TIMESTAMP)), \'%Y-%m\')'
        )
        parts.append(
            f"(SELECT MIN('monthly_peak') AS insight_area, "
            f"{d_expr} AS segment, "
            f'COUNT(*) AS record_count, '
            f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_value, '
            f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_value '
            f'FROM "{target_table}" WHERE "{date_col}" IS NOT NULL GROUP BY 2 ORDER BY total_value DESC NULLS LAST LIMIT 3)'
        )

    sql = "\nUNION ALL\n".join(parts)
    return {
        "intent": "multi_insight",
        "tables": [target_table],
        "columns": ["insight_area", "segment", "record_count", "total_value", "avg_value"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def _extract_forecast_horizon(q_lower: str, default: int = 3) -> int:
    """Extract requested forecast horizon in periods (supports digits and word numbers)."""
    word_nums = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "nine": 9, "twelve": 12}
    m_digit = re.search(r"\bnext\s+(\d+)\s+(?:month|months|period|periods|week|weeks)\b", q_lower)
    if m_digit:
        return max(1, min(24, int(m_digit.group(1))))
    m_word = re.search(r"\bnext\s+(one|two|three|four|five|six|nine|twelve)\s+(?:month|months|period|periods|week|weeks)\b", q_lower)
    if m_word:
        return word_nums[m_word.group(1)]
    return default


def _find_all_dimensions_in_question(q_lower: str, dimensions: list[str]) -> list[str]:
    """Find all categorical dimensions referenced directly or via synonyms in the question."""
    matched: list[str] = []
    for c in dimensions:
        if re.search(rf"\b{re.escape(c.lower().replace('_', ' '))}\b", q_lower) or re.search(rf"\b{re.escape(c.lower())}\b", q_lower):
            matched.append(c)
    for dim_key, synonyms in _DIMENSION_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(syn)}s?\b", q_lower) for syn in synonyms):
            for c in dimensions:
                if c not in matched and (dim_key in c.lower() or any(syn in c.lower() for syn in synonyms)):
                    matched.append(c)
    return matched


def build_segment_risk_sql(
    target_table: str,
    date_col: str | None,
    measure_col: str,
    dimensions: list[str],
    col_types: dict[str, str] | None = None,
) -> str | None:
    """Build a period-half comparison query across dimensions to detect declining or volatile segments."""
    if not dimensions or not measure_col:
        return None
    types_map = col_types or {}
    if date_col:
        dtype_upper = str(types_map.get(date_col, "")).upper()
        d_expr = (
            f'CAST("{date_col}" AS TIMESTAMP)'
            if any(t in dtype_upper for t in ("DATE", "TIMESTAMP"))
            else f'TRY_CAST("{date_col}" AS TIMESTAMP)'
        )
        parts: list[str] = []
        for dim in dimensions[:4]:
            safe_dim = dim.replace("'", "''")
            parts.append(
                f"SELECT MIN('{safe_dim}') AS dimension, "
                f'COALESCE(CAST("{dim}" AS VARCHAR), \'Unknown / NULL\') AS segment, '
                f'SUM(CASE WHEN {d_expr} < bounds.mid_dt THEN 1 ELSE 0 END) AS early_tx, '
                f'SUM(CASE WHEN {d_expr} >= bounds.mid_dt THEN 1 ELSE 0 END) AS recent_tx, '
                f'ROUND(SUM(CASE WHEN {d_expr} < bounds.mid_dt THEN CAST("{measure_col}" AS DOUBLE) ELSE 0 END), 2) AS early_rev, '
                f'ROUND(SUM(CASE WHEN {d_expr} >= bounds.mid_dt THEN CAST("{measure_col}" AS DOUBLE) ELSE 0 END), 2) AS recent_rev, '
                f'COUNT(*) AS total_tx, '
                f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_rev, '
                f'ROUND(STDDEV_SAMP(CAST("{measure_col}" AS DOUBLE)), 2) AS rev_stddev '
                f'FROM "{target_table}" CROSS JOIN bounds '
                f'WHERE {d_expr} IS NOT NULL '
                f'GROUP BY 2'
            )
        return (
            f"WITH bounds AS ("
            f"SELECT MIN({d_expr}) + (MAX({d_expr}) - MIN({d_expr})) / 2 AS mid_dt "
            f'FROM "{target_table}" WHERE {d_expr} IS NOT NULL'
            f") "
            + "\nUNION ALL\n".join(parts)
            + " ORDER BY total_rev DESC"
        )

    parts = []
    for dim in dimensions[:4]:
        safe_dim = dim.replace("'", "''")
        parts.append(
            f"SELECT MIN('{safe_dim}') AS dimension, "
            f'COALESCE(CAST("{dim}" AS VARCHAR), \'Unknown / NULL\') AS segment, '
            f'0 AS early_tx, 0 AS recent_tx, 0.0 AS early_rev, 0.0 AS recent_rev, '
            f'COUNT(*) AS total_tx, '
            f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_rev, '
            f'ROUND(STDDEV_SAMP(CAST("{measure_col}" AS DOUBLE)), 2) AS rev_stddev '
            f'FROM "{target_table}" GROUP BY 2'
        )
    return "\nUNION ALL\n".join(parts) + " ORDER BY total_rev DESC"


def build_forecast_risk_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build historical time-series SQL + metadata for TimeSeriesForecaster and risk analysis."""
    is_forecast_or_risk = any(
        k in q_lower
        for k in (
            "forecast",
            "short-term",
            "short term",
            "business outlook",
            "future outlook",
            "risk outlook",
            "what risks",
            "risks do you see",
            "historical patterns",
            "projection",
            "expected growth",
            "expected decline",
        )
    )
    if not is_forecast_or_risk:
        return None

    classified = classify_schema_columns(cols, col_types)
    date_col = classified["datetimes"][0] if classified["datetimes"] else None
    measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "units" in q_lower))
    if not date_col or not measure_col:
        return None

    horizon = _extract_forecast_horizon(q_lower, default=3)
    types_map = col_types or {}
    dtype_upper = str(types_map.get(date_col, "")).upper()
    if any(t in dtype_upper for t in ("DATE", "TIMESTAMP")):
        date_expr = f'DATE_TRUNC(\'month\', "{date_col}")'
        where_clause = f'WHERE "{date_col}" IS NOT NULL'
    else:
        date_expr = f'DATE_TRUNC(\'month\', TRY_CAST("{date_col}" AS TIMESTAMP))'
        where_clause = f'WHERE TRY_CAST("{date_col}" AS TIMESTAMP) IS NOT NULL'

    sql = (
        f"SELECT {date_expr} AS period, COUNT(*) AS transaction_count, "
        f'ROUND(SUM(CAST("{measure_col}" AS DOUBLE)), 2) AS total_value, '
        f'ROUND(AVG(CAST("{measure_col}" AS DOUBLE)), 2) AS avg_value '
        f'FROM "{target_table}" {where_clause} '
        f"GROUP BY 1 ORDER BY 1 ASC"
    )
    return {
        "intent": "forecast_and_risk",
        "tables": [target_table],
        "columns": ["period", "transaction_count", "total_value", "avg_value"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
        "forecast_meta": {
            "date_col": date_col,
            "value_col": measure_col,
            "horizon": horizon,
            "dimensions": classified["dimensions"][:4],
        },
    }


def build_segment_attention_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build period-half segment comparison SQL for declining revenue or segments needing attention."""
    wants_segment_attention = any(
        k in q_lower
        for k in ("declining", "decline", "dropping", "falling", "need attention", "needs attention", "underperform", "at risk")
    )
    if not wants_segment_attention:
        return None

    classified = classify_schema_columns(cols, col_types)
    measure_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "units" in q_lower))
    date_col = classified["datetimes"][0] if classified["datetimes"] else None
    dims = _find_all_dimensions_in_question(q_lower, classified["dimensions"])
    if not dims:
        dims = classified["dimensions"][:3]
    if not dims or not measure_col:
        return None

    sql = build_segment_risk_sql(target_table, date_col, measure_col, dims, col_types=col_types)
    if not sql:
        return None

    return {
        "intent": "segment_attention",
        "tables": [target_table],
        "columns": ["dimension", "segment", "early_tx", "recent_tx", "early_rev", "recent_rev", "total_tx", "total_rev", "rev_stddev"],
        "joins": [],
        "is_aggregated": True,
        "sql_hint": sql,
    }


def build_comparison_plan(
    q_lower: str,
    target_table: str,
    cols: list[str],
    duckdb_tool: DuckDBTool | None = None,
    col_types: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Deterministically plan category comparison queries with COUNT(*), SUM, and AVG."""
    classified = classify_schema_columns(cols, col_types)
    non_id_cols = [c for c in cols if not is_identifier_col(c)]
    metric_col = _pick_measure_column(q_lower, classified["measures"], prefer_quantity=("quantity" in q_lower or "qty" in q_lower))
    if not metric_col:
        num_keywords = ("revenue", "amount", "sales", "total", "profit", "salary", "value", "price", "cost")
        metric_col = next(
            (c for c in non_id_cols if re.search(rf"\b{re.escape(c.lower())}\b", q_lower)),
            next((c for kw in num_keywords for c in non_id_cols if kw in c.lower()), None),
        )
    if not metric_col:
        return None

    m_vs = re.search(r"\b([a-z0-9_-]+)\s+(?:vs\.?|versus|and)\s+([a-z0-9_-]+)\b", q_lower)
    v1, v2 = (m_vs.group(1), m_vs.group(2)) if m_vs else (None, None)
    if v1 in ("compare", "between", "revenue", "sales") or v2 in ("orders", "records", "rows", "transaction", "transactions"):
        v1, v2 = None, None

    cat_col = next(
        (c for c in non_id_cols if c != metric_col and re.search(rf"\b{re.escape(c.lower())}\b", q_lower)),
        None,
    )
    if not cat_col and v1 and v2 and duckdb_tool is not None:
        # Match mentioned values (e.g., 'Takeaway' and 'In-store') against categorical columns in DuckDB
        try:
            with duckdb_tool._connect_read_only() as conn:
                for cand in classified["dimensions"]:
                    rows = conn.execute(
                        f'SELECT DISTINCT LOWER(TRIM(CAST("{cand}" AS VARCHAR))) FROM "{target_table}" '
                        f'WHERE "{cand}" IS NOT NULL LIMIT 100'
                    ).fetchall()
                    vals = {str(r[0]) for r in rows if r and r[0] is not None}
                    if v1 in vals or v2 in vals:
                        cat_col = cand
                        break
        except Exception:
            pass

    if not cat_col:
        cat_col = next(
            (
                c for c in non_id_cols
                if c != metric_col
                and any(k in c.lower() for k in ("status", "category", "type", "segment", "region", "location", "payment", "channel", "method", "plan"))
            ),
            None,
        )
    if not cat_col:
        return None

    where_clause = ""
    if v1 and v2:
        v1_safe = v1.replace("'", "''")
        v2_safe = v2.replace("'", "''")
        where_clause = f" WHERE LOWER(TRIM(CAST(\"{cat_col}\" AS VARCHAR))) IN ('{v1_safe}', '{v2_safe}')"

    sql = (
        f'SELECT COALESCE(CAST("{cat_col}" AS VARCHAR), \'Unknown / NULL\') AS "{cat_col}", '
        f'COUNT(*) AS order_count, '
        f'ROUND(SUM(CAST("{metric_col}" AS DOUBLE)), 2) AS total_{metric_col}, '
        f'ROUND(AVG(CAST("{metric_col}" AS DOUBLE)), 2) AS avg_{metric_col} '
        f'FROM "{target_table}"{where_clause} '
        f'GROUP BY 1 '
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

    neg_conds = [f't."{nc}" < 0' for nc in numeric_cols]
    z_conds = [f'ABS((t."{nc}" - stats.avg_{nc}) / NULLIF(stats.std_{nc}, 0)) > 3' for nc in numeric_cols]
    dup_cond = f't."{id_col}" IN (SELECT "{id_col}" FROM "{target_table}" GROUP BY "{id_col}" HAVING COUNT(*) > 1)'
    null_conds = [f't."{c}" IS NULL' for c in cols if not is_identifier_col(c)]

    reason_cases: list[str] = []
    if neg_conds:
        reason_cases.append(f"WHEN {' OR '.join(neg_conds)} THEN 'Data Quality Violation (Negative Value)'")
    if z_conds:
        reason_cases.append(f"WHEN {' OR '.join(z_conds)} THEN 'Statistical Outlier (|z| > 3)'")
    reason_cases.append(f"WHEN {dup_cond} THEN 'Operational Irregularity (Duplicate ID)'")
    if null_conds:
        reason_cases.append(f"WHEN {' OR '.join(null_conds)} THEN 'Data Quality Violation (Missing Value)'")
    reason_expr = f"CASE {' '.join(reason_cases)} ELSE 'Operational Irregularity' END AS anomaly_category"

    priority_cases: list[str] = []
    if neg_conds:
        priority_cases.append(f"WHEN {' OR '.join(neg_conds)} THEN 1")
    if z_conds:
        priority_cases.append(f"WHEN {' OR '.join(z_conds)} THEN 2")
    priority_cases.append(f"WHEN {dup_cond} THEN 3")
    order_expr = f"CASE {' '.join(priority_cases)} ELSE 4 END"

    if cte_parts:
        return (
            f'WITH stats AS (SELECT {", ".join(cte_parts)} FROM "{target_table}") '
            f'SELECT {reason_expr}, {select_cols} FROM "{target_table}" AS t CROSS JOIN stats '
            f'WHERE {where_body} ORDER BY {order_expr}, t."{id_col}" ASC LIMIT 500'
        )
    return f'SELECT {reason_expr}, {select_cols} FROM "{target_table}" AS t WHERE {where_body} LIMIT 500'
