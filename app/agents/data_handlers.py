"""Data-engineering fast-path intent detection and handlers for PlannerAgent."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.mcp.duckdb_tool import DuckDBTool


def is_cleaning_intent(question: str) -> bool:
    """Detect dataset cleaning requests (never run mutating SQL; route to dry-run cleaning preview)."""
    q_lower = re.sub(r"\s+", " ", question.lower().strip())
    if re.search(r"\b(clean|scrub|deduplicate|dedup|sanitize)\b.*\b(dataset|table|data|records|rows)\b", q_lower):
        return True
    if re.search(r"\bclean\s+(?:the\s+)?[a-z0-9_]+\b", q_lower):
        return True
    if re.search(r"^(?:delete|remove|drop)\s+(?:duplicate|bad|invalid|dirty|null)\b", q_lower):
        return True
    return False


def is_profiling_intent(question: str) -> bool:
    """Detect dataset profiling requests (missing values, duplicates, data types, unique values)."""
    q_lower = re.sub(r"\s+", " ", question.lower().strip())
    if re.search(r"\bprofile\s+(?:this|the|my|our)?\s*(?:dataset|table|data)\b", q_lower):
        return True
    quality_signals = sum(
        1
        for k in ("missing value", "null", "duplicate", "data type", "unique value", "distinct value", "cardinality")
        if k in q_lower
    )
    return quality_signals >= 2


def is_formatting_check_intent(question: str) -> bool:
    """Detect value-level formatting / consistency check requests."""
    q_lower = re.sub(r"\s+", " ", question.lower().strip())
    return any(
        k in q_lower
        for k in (
            "inconsistent formatting",
            "formatting issue",
            "formatting problem",
            "mixed case",
            "mixed casing",
            "whitespace",
            "leading/trailing",
            "non-numeric",
            "dirty value",
            "formatting in ",
        )
    )


def handle_cleaning_preview(
    duckdb_tool: DuckDBTool,
    question: str,
    rewritten_question: str,
    schema: str,
    scoped_table: str | None,
    user_tables: list[str],
) -> dict[str, Any]:
    """Run cleaning.py in dry-run/preview mode without mutating DuckDB."""
    target_table = scoped_table or (user_tables[0] if len(user_tables) == 1 else None)
    if not target_table:
        return {
            "question": rewritten_question,
            "original_question": question,
            "schema_context": schema,
            "ambiguity_warnings": ["Multiple tables are loaded. Please specify which table to preview cleaning for."],
            "plan": {
                "intent": "clarification_needed",
                "tables": [],
                "columns": [],
                "sql_hint": "",
                "clarification_message": (
                    f"Multiple tables are available ({', '.join(user_tables)}). "
                    "Which table would you like to preview cleaning for?"
                ),
            },
        }

    from app.services.cleaning import preview_clean_dataset

    with duckdb_tool._connect_read_only() as conn:
        df = conn.execute(f'SELECT * FROM "{target_table}"').fetchdf()
    preview = preview_clean_dataset(df, target_table, preview_rows=5)

    steps = preview.get("transformations", [])
    lines = [
        f"### Dry-Run Cleaning Preview for `{target_table}` (Read-Only — No Data Modified)",
        f"- **Rows**: {preview['rows_before']:,} -> {preview['rows_after']:,}",
        f"- **Columns**: {len(preview['columns_before'])} -> {len(preview['columns_after'])}",
        "",
        "#### Proposed Transformations",
    ]
    if steps:
        for idx, step in enumerate(steps, start=1):
            lines.append(
                f"{idx}. **{step.get('step', 'step')}**: {step.get('action', '')} "
                f"({step.get('detail', '')})"
            )
    else:
        lines.append("- No structural transformations required.")
    if preview.get("warnings"):
        lines.append("\n#### Safety Notices")
        for w in preview["warnings"]:
            lines.append(f"- {w}")

    return {
        "question": rewritten_question,
        "original_question": question,
        "schema_context": schema,
        "ambiguity_warnings": [],
        "plan": {
            "intent": "dataset_cleaning_preview",
            "tables": [target_table],
            "columns": preview["columns_after"],
            "sql_hint": "",
            "is_aggregated": False,
            "cleaning_preview": preview,
            "schema_message": "\n".join(lines),
        },
    }


def handle_dataset_profiling(
    duckdb_tool: DuckDBTool,
    question: str,
    rewritten_question: str,
    schema: str,
    scoped_table: str | None,
    user_tables: list[str],
) -> dict[str, Any]:
    """Route dataset profiling directly to app/services/schema_profile.py."""
    target_table = scoped_table or (user_tables[0] if len(user_tables) == 1 else None)
    if not target_table:
        return {
            "question": rewritten_question,
            "original_question": question,
            "schema_context": schema,
            "ambiguity_warnings": ["Multiple tables are loaded. Please specify which table to profile."],
            "plan": {
                "intent": "clarification_needed",
                "tables": [],
                "columns": [],
                "sql_hint": "",
                "clarification_message": (
                    f"Multiple tables are available ({', '.join(user_tables)}). "
                    "Which table would you like to profile?"
                ),
            },
        }

    from app.services.schema_profile import build_schema_profile

    prof = build_schema_profile(duckdb_tool.database_path, target_table)
    cols = prof.get("columns", [])
    dup_rows = prof.get("duplicate_rows", 0)
    lines = [
        f"### Dataset Profile: `{target_table}`",
        f"- **Rows**: {prof.get('row_count', 0):,} | **Columns**: {len(cols)} | **Duplicate Rows**: {dup_rows:,}",
        "",
        "| Column | Type | Missing % | Unique Values | Min | Max |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    profile_rows: list[dict[str, Any]] = []
    for c in cols:
        min_v = c.get("min") if c.get("min") is not None else "—"
        max_v = c.get("max") if c.get("max") is not None else "—"
        lines.append(
            f"| `{c['name']}` | {c['type']} | {c['null_pct']:.1f}% | {c['distinct_count']:,} | {min_v} | {max_v} |"
        )
        profile_rows.append({
            "column": c["name"],
            "type": c["type"],
            "null_pct": c["null_pct"],
            "distinct_count": c["distinct_count"],
            "min": c.get("min"),
            "max": c.get("max"),
        })

    return {
        "question": rewritten_question,
        "original_question": question,
        "schema_context": schema,
        "ambiguity_warnings": [],
        "plan": {
            "intent": "dataset_profile",
            "tables": [target_table],
            "columns": [c["name"] for c in cols],
            "sql_hint": "",
            "is_aggregated": False,
            "profile_data": prof,
            "profile_rows": profile_rows,
            "schema_message": "\n".join(lines),
        },
    }


def handle_formatting_check(
    duckdb_tool: DuckDBTool,
    question: str,
    rewritten_question: str,
    schema: str,
    scoped_table: str | None,
    user_tables: list[str],
) -> dict[str, Any]:
    """Inspect value-level formatting inconsistencies (mixed casing, whitespace, non-numeric strings)."""
    target_table = scoped_table or (user_tables[0] if len(user_tables) == 1 else None)
    if not target_table:
        return {
            "question": rewritten_question,
            "original_question": question,
            "schema_context": schema,
            "ambiguity_warnings": ["Multiple tables are loaded. Please specify which table to check."],
            "plan": {
                "intent": "clarification_needed",
                "tables": [],
                "columns": [],
                "sql_hint": "",
                "clarification_message": (
                    f"Multiple tables are available ({', '.join(user_tables)}). "
                    "Which table would you like to check for formatting issues?"
                ),
            },
        }

    numeric_named_keywords = ("price", "amount", "revenue", "quantity", "qty", "cost", "total", "discount", "age", "score", "rate", "salary", "balance")
    findings: list[dict[str, Any]] = []
    with duckdb_tool._connect_read_only() as conn:
        col_info = conn.execute(f'DESCRIBE "{target_table}"').fetchall()
        for col_name, col_type, *_ in col_info:
            quoted = f'"{col_name}"'
            upper_type = str(col_type).upper()
            is_text = any(t in upper_type for t in ("VARCHAR", "TEXT", "STRING"))
            if not is_text:
                continue
            stats = conn.execute(
                f'SELECT '
                f'  COUNT(DISTINCT {quoted}) AS raw_distinct, '
                f'  COUNT(DISTINCT TRIM(LOWER(CAST({quoted} AS VARCHAR)))) AS norm_distinct, '
                f'  SUM(CASE WHEN {quoted} IS NOT NULL AND {quoted} != TRIM({quoted}) THEN 1 ELSE 0 END) AS ws_count, '
                f'  SUM(CASE WHEN {quoted} IS NOT NULL AND TRY_CAST({quoted} AS DOUBLE) IS NULL THEN 1 ELSE 0 END) AS non_num_count '
                f'FROM "{target_table}"'
            ).fetchone()
            raw_distinct, norm_distinct, ws_count, non_num_count = (
                int(stats[0] or 0),
                int(stats[1] or 0),
                int(stats[2] or 0),
                int(stats[3] or 0),
            )
            is_numeric_named = any(k in col_name.lower() for k in numeric_named_keywords)
            issues: list[str] = []
            if raw_distinct > norm_distinct:
                issues.append(f"mixed casing/whitespace ({raw_distinct} raw vs {norm_distinct} normalized distinct)")
            if ws_count > 0:
                issues.append(f"{ws_count} value(s) with leading/trailing whitespace")
            if is_numeric_named and non_num_count > 0:
                issues.append(f"{non_num_count} non-numeric string(s) in numeric-named column")
            if issues:
                findings.append({
                    "column": col_name,
                    "raw_distinct": raw_distinct,
                    "normalized_distinct": norm_distinct,
                    "whitespace_rows": ws_count,
                    "non_numeric_rows": non_num_count if is_numeric_named else 0,
                    "issues": "; ".join(issues),
                })

    if findings:
        lines = [f"### Formatting Inconsistencies in `{target_table}`", ""]
        for f_item in findings:
            lines.append(f"- **`{f_item['column']}`**: {f_item['issues']}")
        msg = "\n".join(lines)
    else:
        msg = f"No value-level formatting inconsistencies were detected in `{target_table}`."

    return {
        "question": rewritten_question,
        "original_question": question,
        "schema_context": schema,
        "ambiguity_warnings": [],
        "plan": {
            "intent": "formatting_check",
            "tables": [target_table],
            "columns": ["column", "raw_distinct", "normalized_distinct", "whitespace_rows", "non_numeric_rows", "issues"],
            "sql_hint": "",
            "is_aggregated": False,
            "formatting_findings": findings,
            "schema_message": msg,
        },
    }
