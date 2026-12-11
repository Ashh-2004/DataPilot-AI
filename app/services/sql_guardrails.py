"""SQL guardrails: validation, sanitization, and safety enforcement.

Uses sqlglot for parsing and AST inspection rather than fragile regexes.
Enforces SELECT/WITH only, single statement, no DDL/DML/COPY/ATTACH, LIMIT cap, and query timeouts.
"""

import logging
import re
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_ROW_LIMIT = 10_000
MAX_ROW_LIMIT = 50_000
QUERY_TIMEOUT_SECONDS = 30

# Forbidden statement types (AST node classes)
_FORBIDDEN_TYPES = {
    exp.Create, exp.Drop, exp.Insert, exp.Update, exp.Delete,
    exp.Alter, exp.AlterColumn,
}

# Forbidden function / command names (case-insensitive)
_FORBIDDEN_NAMES = {
    "copy", "attach", "detach", "install", "load", "pragma", "export",
    "import", "checkpoint", "vacuum", "call",
    # DuckDB file/network/environment/metadata reading functions
    "read_csv", "read_csv_auto", "read_csv_objects", "sniff_csv",
    "read_parquet", "read_json", "read_json_auto", "read_json_objects",
    "read_ndjson", "read_ndjson_auto", "read_ndjson_objects",
    "read_text", "read_blob", "read_xlsx", "st_read",
    "csv_scan", "json_scan", "parquet_scan", "parquet_metadata", "parquet_schema",
    "parquet_file_metadata", "parquet_kv_metadata",
    "iceberg_scan", "delta_scan", "query_table",
    "sqlite_scan", "postgres_scan", "mysql_scan", "httpfs_request",
    "glob", "getenv", "current_setting", "current_database", "version",
    "duckdb_secrets", "duckdb_secret_types", "duckdb_tables", "duckdb_columns",
    "duckdb_databases", "duckdb_extensions", "duckdb_functions", "duckdb_settings",
    "duckdb_variables", "duckdb_views", "duckdb_indexes", "duckdb_schemas",
    "duckdb_memory", "duckdb_temporary_files", "duckdb_logs",
    "duckdb_prepared_statements", "duckdb_threads", "duckdb_types",
    "duckdb_constraints", "duckdb_dependencies", "duckdb_optimizers",
    "pragma_table_info", "pragma_database_list", "pragma_version", "sql_auto_complete",
    "http_get", "sqlite_attach", "postgres_attach",
    # Resource-exhaustion / DoS functions
    "repeat", "range", "generate_series", "sleep", "pg_sleep",
}

_FORBIDDEN_SCHEMAS = {
    "information_schema", "pg_catalog", "system", "sys", "temp", "duckdb",
}


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi_codes(text: str) -> str:
    """Remove ANSI escape sequences from SQL parser and DuckDB error strings."""
    if not text:
        return ""
    return _ANSI_ESCAPE_RE.sub("", str(text))


class SQLValidationError(ValueError):
    """Raised when a SQL statement violates guardrails."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_sql(
    sql: str,
    table_columns: dict[str, list[str]] | None = None,
    table_schema: dict[str, dict[str, str]] | None = None,
) -> str:
    """Validate and normalise a SQL string for safe read-only execution.

    Enforces:
    - SELECT/WITH only, single statement, no DDL/DML/COPY/ATTACH
    - Automatic LIMIT injection / capping
    - Join safety: forbids missing join keys and ambiguous column names when table_columns is provided
    - Schema-aware validation: column existence, aggregation operand types, and GROUP BY consistency

    Returns the cleaned SQL on success.
    Raises SQLValidationError on any violation.
    """
    sql = _strip_markdown(sql)
    if not sql:
        raise SQLValidationError("Empty SQL statement.")

    if table_columns is None and table_schema is not None:
        table_columns = {tbl: list(cols.keys()) for tbl, cols in table_schema.items()}

    # --- Parse with sqlglot (AST-based validation) -------------------------
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except ParseError as exc:
        raise SQLValidationError(f"SQL parse error: {strip_ansi_codes(str(exc))}") from exc

    if not statements:
        raise SQLValidationError("No SQL statements found.")
    if len(statements) > 1:
        raise SQLValidationError("Only a single SQL statement is allowed.")

    statement = statements[0]
    if statement is None:
        raise SQLValidationError("Failed to parse SQL statement.")

    # --- Check statement type ----------------------------------------------
    if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLValidationError(
            f"Only SELECT/WITH queries are allowed, got {type(statement).__name__}."
        )

    # --- Walk AST for forbidden nodes --------------------------------------
    for node in statement.walk():
        if type(node) in _FORBIDDEN_TYPES:
            raise SQLValidationError(f"Forbidden SQL operation: {type(node).__name__}.")
        # Check function/command names
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = getattr(node, "name", "") or ""
            sql_name = node.sql_name() if hasattr(node, "sql_name") else ""
            if name.lower() in _FORBIDDEN_NAMES or sql_name.lower() in _FORBIDDEN_NAMES:
                bad_name = name or sql_name
                raise SQLValidationError(f"Forbidden SQL function/command: {bad_name}.")

    # --- Schema & internal table blocklist + Table allowlist check ----------
    cte_names = {
        cte.alias_or_name.lower()
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    allowed_tables = {t.lower() for t in table_columns.keys()} if table_columns is not None else None
    for tbl in statement.find_all(exp.Table):
        tdb = (tbl.db or "").lower()
        tcatalog = (tbl.catalog or "").lower()
        tname = (tbl.name or "").lower()
        if tdb in _FORBIDDEN_SCHEMAS or tcatalog in _FORBIDDEN_SCHEMAS:
            raise SQLValidationError(f"Access to system schema '{tbl.db or tbl.catalog}' is forbidden.")
        if tname and tname not in cte_names:
            if allowed_tables is not None and tname not in allowed_tables:
                raise SQLValidationError(
                    f"Unknown or unauthorized table '{tbl.name}'. Allowed tables: {', '.join(sorted(table_columns.keys()))}."
                )
            if tname.startswith("_") or tname.endswith("__raw") or "__v" in tname or tname in {"sqlite_master", "sqlite_schema"}:
                raise SQLValidationError(f"Access to internal or restricted table '{tbl.name}' is forbidden.")

    # --- Join safety checks ------------------------------------------------
    _validate_joins_and_keys(statement)
    if table_columns:
        _validate_ambiguous_columns(statement, table_columns)

    # --- Schema-aware semantic validation ----------------------------------
    if table_schema:
        _validate_column_existence(statement, table_schema, cte_names)
        _validate_aggregations_and_types(statement, table_schema)
    _validate_group_by(statement)

    # --- Ensure a LIMIT exists; add one if missing -------------------------
    cleaned_sql = _ensure_limit(statement)

    return cleaned_sql


def check_join_row_explosion(result_count: int, table_row_counts: dict[str, int]) -> str | None:
    """Check whether a query result suffers from row explosion after joining multiple tables.

    Warns if row count is much larger than the larger input table.
    """
    if not table_row_counts or len(table_row_counts) < 2:
        return None

    max_input = max(table_row_counts.values()) if table_row_counts else 0
    if max_input > 0 and result_count > max(1000, 2 * max_input):
        return (
            f"Row explosion warning: Query returned {result_count:,} rows, which is significantly larger "
            f"than the largest input table ({max_input:,} rows). This may indicate an accidental Cartesian product "
            f"or many-to-many join duplication."
        )
    return None


def _validate_joins_and_keys(statement: exp.Expression) -> None:
    """Ensure explicit join keys are provided and cartesian products are caught."""
    # 1. Check exp.Join nodes
    for join in statement.find_all(exp.Join):
        has_on = join.args.get("on") is not None
        has_using = join.args.get("using") is not None
        kind = (join.args.get("kind") or "").upper()
        if not (has_on or has_using or "CROSS" in kind or "NATURAL" in kind):
            table_name = join.this.name if hasattr(join.this, "name") else str(join.this)
            raise SQLValidationError(
                f"Missing join keys: JOIN on '{table_name}' does not specify an ON or USING condition."
            )

    # 2. Check comma-separated tables in FROM clause
    from_clause = statement.find(exp.From)
    if from_clause:
        from_tables = []
        if hasattr(from_clause, "this") and isinstance(from_clause.this, exp.Table):
            from_tables.append(from_clause.this.name)
        for expr in getattr(from_clause, "expressions", []):
            if isinstance(expr, exp.Table):
                from_tables.append(expr.name)
        if len(from_tables) > 1:
            where_clause = statement.find(exp.Where)
            if not where_clause or not any(isinstance(node, exp.EQ) for node in where_clause.walk()):
                raise SQLValidationError(
                    f"Missing join keys: Multiple tables ({', '.join(from_tables)}) in FROM clause without an equality join condition in WHERE."
                )


def _validate_ambiguous_columns(statement: exp.Expression, table_columns: dict[str, list[str]]) -> None:
    """Ensure column references in multi-table queries are qualified if they exist in multiple tables."""
    referenced_tables: set[str] = set()
    for t in statement.find_all(exp.Table):
        if t.name:
            referenced_tables.add(t.name.lower())

    if len(referenced_tables) <= 1:
        return

    col_counts: dict[str, list[str]] = {}
    for tbl_name, cols in table_columns.items():
        if tbl_name.lower() in referenced_tables:
            for c in cols:
                col_counts.setdefault(c.lower(), []).append(tbl_name)

    ambiguous_names = {c: tbls for c, tbls in col_counts.items() if len(tbls) > 1}
    if not ambiguous_names:
        return

    for col_node in statement.find_all(exp.Column):
        col_ident = (col_node.name or "").lower()
        table_qualifier = col_node.table
        if not table_qualifier and col_ident in ambiguous_names:
            conflicts = ambiguous_names[col_ident]
            raise SQLValidationError(
                f"Ambiguous column reference: '{col_node.name}' appears in multiple tables ({', '.join(conflicts)}). "
                f"Qualify it with its table name (e.g. \"{conflicts[0]}\".\"{col_node.name}\")."
            )


def explain_sql(sql: str, connection: Any) -> str | None:
    """Run EXPLAIN on a SQL statement and return the sanitized error message, or None on success."""
    try:
        connection.execute(f"EXPLAIN {sql}")
        return None
    except Exception as exc:
        return strip_ansi_codes(str(exc))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_markdown(sql: str) -> str:
    """Remove markdown code fences and trailing semicolons."""
    cleaned = re.sub(r"(?is)```(?:sql)?", "", sql).replace("```", "").strip()
    # Remove single trailing semicolon (leave SQL intact)
    if cleaned.endswith(";"):
        if cleaned.count(";") == 1 or not cleaned[:-1].rstrip().endswith(";"):
            cleaned = cleaned[:-1].rstrip()
    return cleaned


def _ensure_limit(statement: exp.Expression) -> str:
    """If the outermost SELECT/set-operation has no LIMIT, add one."""
    if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return statement.sql(dialect="duckdb")

    # Check only the outermost LIMIT (not inner CTE/subquery LIMITs)
    limit_node = statement.args.get("limit")
    if limit_node is not None:
        limit_val = limit_node.expression
        if not (isinstance(limit_val, exp.Literal) and limit_val.is_int):
            raise SQLValidationError("LIMIT must be a non-negative integer literal.")
        val = int(limit_val.this)
        if val < 0:
            raise SQLValidationError("LIMIT must be a non-negative integer literal.")
        if val > MAX_ROW_LIMIT:
            limit_val.set("this", str(MAX_ROW_LIMIT))
        return statement.sql(dialect="duckdb")

    return statement.sql(dialect="duckdb") + f" LIMIT {DEFAULT_ROW_LIMIT}"


def _is_identifier_col(col_name: str) -> bool:
    """Return True if column name represents an identifier rather than a numerical measure."""
    cl = str(col_name).lower().strip()
    return (
        cl == "id"
        or cl.endswith(("_id", "_key", "_code"))
        or cl in {"orderid", "customerid", "productid", "userid", "recordid", "transactionid"}
    )


def _is_numeric_duckdb_type(duckdb_type: str) -> bool:
    """Return True if a DuckDB type string is numeric."""
    up = str(duckdb_type).upper()
    return any(
        t in up
        for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "REAL")
    )


def _resolve_col_type(
    col_node: exp.Column,
    table_schema: dict[str, dict[str, str]],
    alias_to_table: dict[str, str],
) -> tuple[str | None, str | None]:
    """Resolve (actual_col_name, duckdb_type) for a Column AST node against table_schema."""
    col_name = col_node.name
    if not col_name:
        return None, None
    tbl_ref = col_node.table
    if tbl_ref:
        actual_tbl = alias_to_table.get(tbl_ref.lower(), tbl_ref)
        for tname, cols in table_schema.items():
            if tname.lower() == actual_tbl.lower():
                for cname, ctype in cols.items():
                    if cname.lower() == col_name.lower():
                        return cname, ctype
        return None, None

    for tname in alias_to_table.values():
        for real_tbl, cols in table_schema.items():
            if real_tbl.lower() == tname.lower():
                for cname, ctype in cols.items():
                    if cname.lower() == col_name.lower():
                        return cname, ctype
    return None, None


def _build_alias_map(statement: exp.Expression, table_schema: dict[str, dict[str, str]]) -> dict[str, str]:
    """Map table aliases (and table names) in a statement to actual table names."""
    alias_map: dict[str, str] = {}
    schema_lower = {k.lower(): k for k in table_schema.keys()}
    for tbl in statement.find_all(exp.Table):
        tname = tbl.name
        if not tname:
            continue
        real_name = schema_lower.get(tname.lower(), tname)
        alias_map[tname.lower()] = real_name
        if tbl.alias:
            alias_map[tbl.alias.lower()] = real_name
    return alias_map


def _validate_column_existence(
    statement: exp.Expression,
    table_schema: dict[str, dict[str, str]],
    cte_names: set[str],
) -> None:
    """Validate that referenced columns exist in the queried tables when no CTEs obscure them."""
    if cte_names:
        return

    alias_map = _build_alias_map(statement, table_schema)
    if not alias_map:
        return

    # Only check if all referenced tables exist in table_schema
    schema_lower = {k.lower(): k for k in table_schema.keys()}
    referenced_real_tables = [t for t in set(alias_map.values()) if t.lower() in schema_lower]
    if not referenced_real_tables:
        return

    # Collect SELECT aliases and subquery aliases
    select_aliases = {
        alias.alias_or_name.lower()
        for alias in statement.find_all(exp.Alias)
        if alias.alias_or_name
    }

    for col_node in statement.find_all(exp.Column):
        col_name = col_node.name
        if not col_name or col_name == "*":
            continue
        if col_name.lower() in select_aliases and not col_node.table:
            continue
        # Skip DuckDB date_part keywords like 'month' if parsed as Column
        if col_node.parent and isinstance(col_node.parent, (exp.DateTrunc, exp.Extract)):
            continue
        resolved_col, _ = _resolve_col_type(col_node, table_schema, alias_map)
        if resolved_col is None:
            avail = sorted({c for t in referenced_real_tables for c in table_schema.get(t, {}).keys()})
            raise SQLValidationError(
                f"Unknown column '{col_name}' in table(s) {', '.join(referenced_real_tables)}. "
                f"Available columns: {', '.join(avail)}."
            )


def _validate_aggregations_and_types(
    statement: exp.Expression,
    table_schema: dict[str, dict[str, str]],
) -> None:
    """Reject numeric-only aggregations (SUM, AVG, MEDIAN, STDDEV, VARIANCE) on VARCHAR, DATE, TIMESTAMP, or identifier columns."""
    alias_map = _build_alias_map(statement, table_schema)
    numeric_agg_types = (exp.Sum, exp.Avg, exp.Stddev, exp.StddevPop, exp.StddevSamp, exp.Variance, exp.Median)
    numeric_agg_names = {"sum", "avg", "mean", "median", "stddev", "stddev_samp", "stddev_pop", "variance"}

    for node in statement.walk():
        agg_name: str | None = None
        if isinstance(node, numeric_agg_types):
            agg_name = node.sql_name().upper() if hasattr(node, "sql_name") else type(node).__name__.upper()
        elif isinstance(node, exp.Anonymous):
            nm = (getattr(node, "name", "") or "").lower()
            if nm in numeric_agg_names:
                agg_name = nm.upper()
        if not agg_name:
            continue

        # Check columns inside the aggregate expression (skip window over inner COUNT(*))
        inner_expr = node.this if hasattr(node, "this") else None
        if inner_expr is None:
            continue
        if any(isinstance(sub, exp.Count) for sub in inner_expr.walk()):
            continue

        for col_node in inner_expr.find_all(exp.Column):
            if_anc = col_node.find_ancestor(exp.If)
            if if_anc is not None and if_anc.this is not None:
                # Ignore columns referenced only inside a CASE WHEN condition (not the summed/averaged value)
                if any(c is col_node for c in if_anc.this.find_all(exp.Column)):
                    continue
            resolved_col, col_type = _resolve_col_type(col_node, table_schema, alias_map)
            if resolved_col is None or col_type is None:
                continue
            if _is_identifier_col(resolved_col):
                raise SQLValidationError(
                    f"Invalid aggregation: {agg_name}() cannot be applied to identifier column '{resolved_col}'. "
                    f'Use COUNT("{resolved_col}") or COUNT(DISTINCT "{resolved_col}") instead.'
                )
            if not _is_numeric_duckdb_type(col_type):
                raise SQLValidationError(
                    f"Invalid aggregation: {agg_name}() cannot be applied to {col_type} column '{resolved_col}'."
                )


def _validate_group_by(statement: exp.Expression) -> None:
    """Validate that SELECT queries mixing aggregate functions and non-aggregated columns include GROUP BY."""
    agg_classes = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Stddev, exp.StddevPop, exp.StddevSamp, exp.Variance, exp.Median)
    extra_agg_names = {"skewness", "kurtosis", "percentile_cont", "percentile_disc", "approx_quantile", "mode"}
    for select_node in statement.find_all(exp.Select):
        has_agg = False
        has_non_agg_col = False
        for proj in select_node.expressions:
            # Unwrap alias
            expr = proj.this if isinstance(proj, exp.Alias) else proj
            if isinstance(expr, exp.Window):
                continue
            has_proj_agg = any(
                (
                    isinstance(n, agg_classes)
                    or (isinstance(n, exp.Anonymous) and str(n.name or "").lower() in extra_agg_names)
                )
                and n.find_ancestor(exp.Select) is select_node
                for n in expr.walk()
            )
            if has_proj_agg:
                has_agg = True
            else:
                # Check if projection references any real column outside aggregate/window
                for col in expr.find_all(exp.Column):
                    # Ignore window functions nested inside
                    if col.find_ancestor(exp.Window) is None:
                        has_non_agg_col = True
                        break
        if has_agg and has_non_agg_col and select_node.args.get("group") is None:
            raise SQLValidationError(
                "Invalid GROUP BY: SELECT mixes aggregated and non-aggregated columns without a GROUP BY clause."
            )


def attempt_safe_sql_correction(
    sql: str,
    error_msg: str,
    table_schema: dict[str, dict[str, str]],
    question: str = "",
) -> str | None:
    """Attempt a deterministic, schema-aware AST correction when SQL fails validation or DuckDB binder checks.

    Returns corrected SQL if a safe fix is possible without altering user intent, else None.
    """
    if not sql or not table_schema:
        return None
    try:
        stmt = sqlglot.parse_one(_strip_markdown(sql), read="duckdb")
    except Exception:
        return None

    q_lower = (question or "").lower()
    alias_map = _build_alias_map(stmt, table_schema)
    modified = False

    # Identify monetary / measure columns in referenced tables
    referenced_tables = [t for t in set(alias_map.values()) if t in table_schema]
    all_numeric_cols: list[str] = []
    for t in referenced_tables:
        for cname, ctype in table_schema[t].items():
            if _is_numeric_duckdb_type(ctype) and not _is_identifier_col(cname):
                all_numeric_cols.append(cname)

    monetary_keywords = ("total_spent", "total_amount", "revenue", "sales", "amount", "total", "price", "cost", "profit")
    best_monetary_col = next(
        (c for kw in monetary_keywords for c in all_numeric_cols if kw in c.lower()),
        all_numeric_cols[0] if all_numeric_cols else None,
    )

    wants_revenue = any(k in q_lower for k in ("revenue", "sales", "spent", "amount", "money", "income", "earn", "generat"))
    wants_distinct = any(k in q_lower for k in ("unique", "distinct"))

    # 1. Fix SUM(identifier/VARCHAR) or AVG(identifier/VARCHAR)
    for node in list(stmt.find_all((exp.Sum, exp.Avg))):
        inner = node.this
        if inner is None:
            continue
        cols_in_agg = list(inner.find_all(exp.Column))
        if len(cols_in_agg) != 1:
            continue
        col_node = cols_in_agg[0]
        resolved_col, col_type = _resolve_col_type(col_node, table_schema, alias_map)
        if resolved_col is None or col_type is None:
            continue
        if _is_identifier_col(resolved_col) or not _is_numeric_duckdb_type(col_type):
            if wants_revenue and best_monetary_col and isinstance(node, exp.Sum):
                col_node.set("this", exp.to_identifier(best_monetary_col, quoted=True))
                modified = True
            elif _is_identifier_col(resolved_col) and isinstance(node, exp.Sum) and not wants_revenue:
                count_expr: exp.Expression = (
                    exp.Distinct(expressions=[col_node.copy()]) if wants_distinct else col_node.copy()
                )
                node.replace(exp.Count(this=count_expr))
                modified = True

    # 2. Fix missing GROUP BY when mixing aggregated and non-aggregated columns
    agg_classes = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Stddev, exp.Variance, exp.Median)
    for select_node in stmt.find_all(exp.Select):
        has_agg = False
        group_cols: list[exp.Expression] = []
        for proj in select_node.expressions:
            expr = proj.this if isinstance(proj, exp.Alias) else proj
            if isinstance(expr, exp.Window):
                continue
            if any(isinstance(n, agg_classes) for n in expr.walk()):
                has_agg = True
            else:
                for col in expr.find_all(exp.Column):
                    if col.find_ancestor(exp.Window) is None:
                        group_cols.append(col.copy())
        if has_agg and group_cols and select_node.args.get("group") is None:
            select_node.set("group", exp.Group(expressions=group_cols))
            modified = True

    if not modified:
        return None

    corrected = stmt.sql(dialect="duckdb")
    try:
        return validate_sql(corrected, table_schema=table_schema)
    except SQLValidationError:
        return None


