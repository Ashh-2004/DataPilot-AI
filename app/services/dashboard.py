"""Interactive dashboard utilities: chart recommendation, KPI cards, filtering, and validated drill-down SQL."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _is_numeric_col(df: pd.DataFrame, col: str) -> bool:
    return pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])


def _is_identifier_col(col: str) -> bool:
    cl = col.lower().strip()
    return cl == "id" or cl.endswith("_id") or cl in ("orderid", "customerid", "productid", "userid", "recordid")


def _is_date_col(df: pd.DataFrame, col: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        return True
    col_lower = col.lower()
    if any(k in col_lower for k in ("period", "date", "month", "year", "time", "day", "week")):
        return True
    return False


def recommend_chart_spec(
    results: list[dict[str, Any]],
    columns: list[str] | None = None,
    question: str = "",
) -> dict[str, Any] | None:
    """Recommend an appropriate Plotly chart specification from actual query results."""
    if not results:
        return None
    df = pd.DataFrame(results)
    if df.empty:
        return None

    cols = [c for c in (columns or list(df.columns)) if c in df.columns]
    if not cols:
        return None

    all_numeric_cols = [c for c in cols if _is_numeric_col(df, c)]
    numeric_cols = [c for c in all_numeric_cols if not _is_identifier_col(c)] or all_numeric_cols
    date_cols = [c for c in cols if _is_date_col(df, c) and c not in numeric_cols]
    cat_cols = [c for c in cols if c not in numeric_cols and c not in date_cols]

    if not numeric_cols:
        return None

    y_col = numeric_cols[0]
    q_lower = question.lower()

    # 0. Suppress charts on 1x1 scalar KPIs (e.g. total_revenue, avg_order_value)
    if len(df) == 1 and len(numeric_cols) == 1 and not cat_cols and not date_cols:
        return None

    # Honor explicit chart type requested in question
    explicit_type: str | None = None
    if any(k in q_lower for k in ("line chart", "line graph", "line plot")):
        explicit_type = "line"
    elif any(k in q_lower for k in ("area chart", "area graph")):
        explicit_type = "area"
    elif any(k in q_lower for k in ("pie chart", "donut chart")):
        explicit_type = "pie"
    elif any(k in q_lower for k in ("scatter plot", "scatter chart")):
        explicit_type = "scatter"
    elif any(k in q_lower for k in ("bar chart", "bar graph", "column chart")):
        explicit_type = "bar"

    # 1. Time-series -> line chart (or explicit type)
    if date_cols and len(df) >= 2:
        x_col = date_cols[0]
        ctype = explicit_type or "line"
        return {
            "chart_type": ctype,
            "type": ctype,
            "title": f"{y_col} over {x_col}",
            "x": x_col,
            "y": y_col,
            "alternatives": ["line", "area", "bar"],
        }

    # 2. Single numeric column (e.g. distribution) -> histogram
    if len(cols) == 1 and len(df) >= 5:
        return {
            "chart_type": "histogram",
            "type": "histogram",
            "title": f"Distribution of {y_col}",
            "x": y_col,
            "y": "count",
            "alternatives": ["histogram", "box"],
        }

    # 3. Two+ numeric columns with no categorical axis -> scatter (or explicit type)
    if len(numeric_cols) >= 2 and not cat_cols:
        ctype = explicit_type or "scatter"
        return {
            "chart_type": ctype,
            "type": ctype,
            "title": f"{numeric_cols[1]} vs {numeric_cols[0]}",
            "x": numeric_cols[0],
            "y": numeric_cols[1],
            "alternatives": ["scatter", "line", "bar"],
        }

    # 4. Categorical + Numeric
    if cat_cols:
        x_col = cat_cols[0]
        n_unique = int(df[x_col].nunique(dropna=True))
        wants_share = any(k in q_lower for k in ("share", "proportion", "percentage", "breakdown", "split"))
        if explicit_type:
            return {
                "chart_type": explicit_type,
                "type": explicit_type,
                "title": f"{y_col} by {x_col}",
                "x": x_col,
                "y": y_col,
                "alternatives": ["bar", "line", "pie"] if n_unique <= 8 else ["bar", "line"],
            }
        if wants_share and 2 <= n_unique <= 6:
            return {
                "chart_type": "pie",
                "type": "pie",
                "title": f"{y_col} Share by {x_col}",
                "x": x_col,
                "y": y_col,
                "alternatives": ["pie", "bar"],
            }
        return {
            "chart_type": "bar",
            "type": "bar",
            "title": f"{y_col} by {x_col}",
            "x": x_col,
            "y": y_col,
            "alternatives": ["bar", "pie", "line"] if n_unique <= 8 else ["bar", "line"],
        }

    return None


def compute_kpi_cards(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute real KPI summary cards strictly from the given DataFrame."""
    if df is None or df.empty:
        return [{"label": "Rows", "value": "0"}]

    cards: list[dict[str, str]] = [
        {"label": "Rows", "value": f"{len(df):,}"},
        {"label": "Columns", "value": f"{len(df.columns):,}"},
    ]
    all_numeric_cols = [c for c in df.columns if _is_numeric_col(df, c)]
    numeric_cols = [c for c in all_numeric_cols if not _is_identifier_col(c)] or all_numeric_cols
    for col in numeric_cols[:2]:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if not series.empty:
            cards.append({"label": f"Total {col}", "value": f"{series.sum():,.2f}"})
            cards.append({"label": f"Avg {col}", "value": f"{series.mean():,.2f}"})
            break
    return cards[:4]


def detect_hierarchy(columns: list[str]) -> list[str]:
    """Detect a drill-down hierarchy (e.g. Region -> Category -> Product) from available columns."""
    col_map = {c.lower(): c for c in columns}
    tiers = [
        ("region", "country", "state", "city", "territory", "area", "department"),
        ("category", "product_category", "segment", "sub_category", "team", "type"),
        ("product", "product_name", "item", "sku", "customer_name", "name"),
    ]
    hierarchy: list[str] = []
    for tier_keywords in tiers:
        match = next((col_map[k] for k in tier_keywords if k in col_map), None)
        if not match:
            match = next(
                (orig for low, orig in col_map.items() if any(k in low for k in tier_keywords) and orig not in hierarchy),
                None,
            )
        if match and match not in hierarchy:
            hierarchy.append(match)
    return hierarchy


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _quote_literal(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return str(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def build_drilldown_sql(
    table_name: str,
    table_columns: list[str],
    filters: dict[str, Any] | None = None,
    group_by: str | None = None,
    metric_col: str | None = None,
    limit: int = 200,
) -> str:
    """Build a safe, validated DuckDB SELECT query for hierarchical drill-down."""
    allowed_cols = set(table_columns)
    where_parts: list[str] = []
    for col, val in (filters or {}).items():
        if col not in allowed_cols:
            raise ValueError(f"Unknown filter column '{col}' for table '{table_name}'.")
        if val is None:
            where_parts.append(f"{_quote_ident(col)} IS NULL")
        else:
            where_parts.append(f"{_quote_ident(col)} = {_quote_literal(val)}")

    where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
    tbl_q = _quote_ident(table_name)

    if group_by:
        if group_by not in allowed_cols:
            raise ValueError(f"Unknown group_by column '{group_by}' for table '{table_name}'.")
        grp_q = _quote_ident(group_by)
        if metric_col and metric_col in allowed_cols:
            met_q = _quote_ident(metric_col)
            return (
                f"SELECT {grp_q}, SUM({met_q}) AS total_{metric_col}, COUNT(*) AS record_count "
                f"FROM {tbl_q}{where_sql} GROUP BY {grp_q} ORDER BY total_{metric_col} DESC LIMIT {int(limit)}"
            )
        return (
            f"SELECT {grp_q}, COUNT(*) AS record_count "
            f"FROM {tbl_q}{where_sql} GROUP BY {grp_q} ORDER BY record_count DESC LIMIT {int(limit)}"
        )

    return f"SELECT * FROM {tbl_q}{where_sql} LIMIT {int(limit)}"
