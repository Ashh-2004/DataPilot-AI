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

def validate_sql(sql: str, table_columns: dict[str, list[str]] | None = None) -> str:
    """Validate and normalise a SQL string for safe read-only execution.

    Enforces:
    - SELECT/WITH only, single statement, no DDL/DML/COPY/ATTACH
    - Automatic LIMIT injection / capping
    - Join safety: forbids missing join keys and ambiguous column names when table_columns is provided

    Returns the cleaned SQL on success.
    Raises SQLValidationError on any violation.
    """
    sql = _strip_markdown(sql)
    if not sql:
        raise SQLValidationError("Empty SQL statement.")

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

