"""Executor agent: executes plans, runs self-correction loop, and applies SQL guardrails."""

from datetime import date
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml
from langchain_ollama import ChatOllama

from app.mcp.duckdb_tool import DuckDBTool
from app.mcp.neo4j_tool import Neo4jTool
from app.services.agent_security import redact_sensitive_error, sanitize_prompt_input, truncate_model_output
from app.services.sql_guardrails import (
    SQLValidationError,
    attempt_safe_sql_correction,
    check_join_row_explosion,
    strip_ansi_codes,
    validate_sql,
)

LOGGER = logging.getLogger(__name__)
MAX_RETRIES = 3


class ExecutorAgent:
    """Executes SQL queries with EXPLAIN validation, self-correction, and graceful fallbacks."""

    def __init__(
        self,
        duckdb_tool: DuckDBTool,
        neo4j_tool: Neo4jTool,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.duckdb_tool = duckdb_tool
        self.neo4j_tool = neo4j_tool
        self.model = model
        self.base_url = base_url
        timeout_s = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0,
            num_ctx=3072,
            num_predict=500,
            client_kwargs={"timeout": timeout_s},
        )
        self.few_shot_examples = self._load_few_shot_examples()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        self.sql_backend = os.getenv("SQL_BACKEND", "ollama").lower()

    @staticmethod
    def _load_few_shot_examples() -> str:
        """Load few-shot examples from app/prompts/examples.yaml."""
        examples_path = Path(__file__).resolve().parent.parent / "prompts" / "examples.yaml"
        if not examples_path.exists():
            return ""
        try:
            with open(examples_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            examples = data.get("examples", [])
            lines = ["Here are examples of questions and their correct DuckDB SQL queries:"]
            for ex in examples[:15]:
                q = ex.get("question", "")
                sql = ex.get("sql", "").strip()
                lines.append(f"Question: {q}\nSQL: {sql}\n")
            return "\n".join(lines)
        except Exception:
            return ""

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute the query plan with self-correction retry loop."""
        from app.api.main import SQL_FAILURE_COUNT, SQL_RETRY_COUNT

        plan = state.get("plan", {})
        if plan.get("intent") in (
            "clarification_needed",
            "schema_lookup",
            "dataset_cleaning_preview",
            "dataset_profile",
            "formatting_check",
            "conversational",
            "visualization_advice",
            "explain_sql",
            "explain_forecast",
            "anomaly_explanation",
            "ml_recommendations",
            "out_of_scope",
        ):
            msg = (
                plan.get("response_message")
                or plan.get("schema_message")
                or plan.get("clarification_message")
                or "Could you please clarify which table you would like to query?"
            )
            intent_val = plan.get("intent")
            out_results: list[dict[str, Any]] = []
            out_cols: list[str] = []
            if intent_val == "schema_lookup":
                out_cols = list(plan.get("columns", []))
            elif intent_val == "dataset_profile":
                out_results = list(plan.get("profile_rows", []))
                out_cols = ["column", "type", "null_pct", "distinct_count", "min", "max"] if out_results else []
            elif intent_val == "formatting_check":
                out_results = list(plan.get("formatting_findings", []))
                out_cols = list(plan.get("columns", [])) if out_results else []
            elif intent_val == "dataset_cleaning_preview":
                preview = plan.get("cleaning_preview", {})
                out_results = list(preview.get("after_preview", []))
                out_cols = list(preview.get("columns_after", [])) if out_results else []

            return {
                "results": out_results,
                "columns": out_cols,
                "final_sql": None,
                "sql_attempts": [],
                "retry_count": 0,
                "error": None,
                "is_aggregated": False,
                "answer": msg,
                "key_insights": list(plan.get("key_insights", [])),
                "limitations": [],
                "follow_up_questions": list(plan.get("follow_up_questions", [])),
            }

        question = state.get("question", "")
        schema = state.get("schema_context", "") or self.duckdb_tool.schema_context()
        initial_sql = str(plan.get("sql_hint", "")).strip()

        sql_attempts: list[dict[str, Any]] = []
        current_sql = initial_sql
        results: list[dict[str, Any]] = []
        last_error: str | None = None

        # Self-correction loop: attempt initial SQL, then up to MAX_RETRIES
        for attempt in range(MAX_RETRIES + 1):
            if not current_sql:
                last_error = "No SQL statement generated"
                sql_attempts.append({"attempt": attempt, "sql": "", "error": last_error})
                current_sql = self._generate_sql(question, schema, attempt=attempt, prev_error=last_error)
                continue

            # Strip markdown fences
            clean_sql = self._clean_sql_string(current_sql)

            # Step 1: Pre-flight EXPLAIN check & validation
            explain_err = self.duckdb_tool.explain_query(clean_sql)
            if explain_err:
                explain_err = strip_ansi_codes(explain_err)
                LOGGER.warning("Attempt %d SQL failed EXPLAIN: %s (query: %s)", attempt + 1, explain_err, clean_sql)
                sql_attempts.append({"attempt": attempt + 1, "sql": clean_sql, "error": explain_err})
                last_error = explain_err
                if attempt < MAX_RETRIES:
                    SQL_RETRY_COUNT.inc()
                    current_sql = self._recover_or_regenerate_sql(
                        question, schema, clean_sql, attempt=attempt + 1, error_msg=explain_err
                    )
                continue

            # Step 2: Execution with timing & audit logging
            try:
                exec_started = time.perf_counter()
                results = self.duckdb_tool.execute_read_only(clean_sql)
                elapsed_ms = (time.perf_counter() - exec_started) * 1000.0
                sql_attempts.append({
                    "attempt": attempt + 1,
                    "sql": clean_sql,
                    "error": None,
                    "rows": len(results),
                    "elapsed_ms": round(elapsed_ms, 2),
                })
                
                # Query succeeded!
                LOGGER.info(
                    "executor stage=query_complete attempt=%d rows=%d elapsed_ms=%.1f sql=%s",
                    attempt + 1,
                    len(results),
                    elapsed_ms,
                    clean_sql,
                )
                if self.neo4j_tool is not None:
                    self.neo4j_tool.record_query(question, {"sql_hint": clean_sql, "intent": plan.get("intent", "")})
                columns = list(results[0].keys()) if results else []

                # Join row explosion check & warning
                warnings: list[str] = []
                user_tables = self.duckdb_tool.list_user_tables()
                referenced = [t for t in user_tables if f'"{t}"' in clean_sql or f" {t} " in clean_sql or f" {t}," in clean_sql]
                if len(referenced) > 1:
                    row_counts = self.duckdb_tool.get_table_row_counts(referenced)
                    explosion_warn = check_join_row_explosion(len(results), row_counts)
                    if explosion_warn:
                        LOGGER.warning(explosion_warn)
                        warnings.append(explosion_warn)

                from app.agents.planner import PlannerAgent
                is_agg = bool(plan.get("is_aggregated")) or PlannerAgent._is_aggregated_sql(clean_sql)

                forecast_result: dict[str, Any] = {}
                segment_risks: list[dict[str, Any]] = []
                if plan.get("intent") == "forecast_and_risk" and results:
                    f_meta = plan.get("forecast_meta", {})
                    horizon = int(f_meta.get("horizon") or 3)
                    try:
                        import pandas as pd
                        from app.ml.forecaster import TimeSeriesForecaster
                        forecast_result = TimeSeriesForecaster.forecast(
                            pd.DataFrame(results),
                            date_col="period",
                            value_col="total_value",
                            horizon=horizon,
                            granularity="monthly",
                        )
                    except Exception as f_exc:
                        LOGGER.warning("TimeSeriesForecaster failed: %s", f_exc)
                        forecast_result = {"status": "skipped", "reason": str(f_exc)}

                    dims = f_meta.get("dimensions") or []
                    target_tbl = (plan.get("tables") or [None])[0]
                    if target_tbl and dims and f_meta.get("value_col"):
                        try:
                            from app.agents import sql_builders
                            schema_types = self.duckdb_tool.get_table_schema_types()
                            seg_sql = sql_builders.build_segment_risk_sql(
                                target_tbl,
                                f_meta.get("date_col"),
                                f_meta["value_col"],
                                dims,
                                col_types=schema_types.get(target_tbl, {}),
                            )
                            if seg_sql:
                                segment_risks = self.duckdb_tool.execute_readonly(seg_sql)
                        except Exception as s_exc:
                            LOGGER.debug("Segment risk query skipped: %s", s_exc)

                return {
                    "results": results,
                    "columns": columns,
                    "final_sql": clean_sql,
                    "sql_attempts": sql_attempts,
                    "retry_count": attempt,
                    "error": None,
                    "is_aggregated": is_agg,
                    "limitations": warnings,
                    "forecast_result": forecast_result,
                    "segment_risks": segment_risks,
                }
            except Exception as exc:
                last_error = strip_ansi_codes(str(exc))
                LOGGER.warning("Attempt %d SQL execution error: %s", attempt + 1, last_error)
                sql_attempts.append({"attempt": attempt + 1, "sql": clean_sql, "error": last_error})
                if attempt < MAX_RETRIES:
                    SQL_RETRY_COUNT.inc()
                    current_sql = self._recover_or_regenerate_sql(
                        question, schema, clean_sql, attempt=attempt + 1, error_msg=last_error
                    )

        # All retries exhausted: graceful fallback
        SQL_FAILURE_COUNT.inc()
        last_error = strip_ansi_codes(last_error or "")
        LOGGER.error("All %d SQL attempts failed for question %r: %s", MAX_RETRIES + 1, question, last_error)
        fallback = self._build_graceful_fallback(question, last_error, sql_attempts, plan=plan)
        return {
            "results": [],
            "columns": [],
            "final_sql": None,
            "sql_attempts": sql_attempts,
            "retry_count": MAX_RETRIES,
            "error": last_error,
            "answer": fallback["answer"],
            "key_insights": fallback["key_insights"],
            "limitations": fallback["limitations"],
            "follow_up_questions": fallback["follow_up_questions"],
        }

    def _recover_or_regenerate_sql(
        self,
        question: str,
        schema: str,
        failed_sql: str,
        attempt: int,
        error_msg: str,
    ) -> str:
        """Reinspect schema, attempt deterministic AST correction first, and fall back to LLM regeneration."""
        try:
            table_schema = self.duckdb_tool.get_table_schema_types(force_refresh=True)
            corrected = attempt_safe_sql_correction(failed_sql, error_msg, table_schema, question=question)
            if corrected and corrected.strip() != failed_sql.strip():
                LOGGER.info("Deterministic AST SQL correction succeeded on attempt %d", attempt)
                return corrected
            fresh_schema = self.duckdb_tool.schema_context() or schema
        except Exception:
            fresh_schema = schema
        return self._generate_sql(question, fresh_schema, attempt=attempt, prev_error=error_msg)

    def _generate_sql(self, question: str, schema: str, attempt: int, prev_error: str | None) -> str:
        """Generate or fix SQL using Ollama or optional Gemini backend with different retry strategies."""
        today_str = date.today().isoformat()
        user_tables = self.duckdb_tool.list_user_tables()
        tables_str = ", ".join([f'"{t}"' for t in user_tables]) if user_tables else "no table loaded"
        
        # Strategy progression across retries (always preserve user filters, joins, and groupings)
        if attempt == 1:
            strategy = (
                "STRATEGY: FIX THE SPECIFIC ERROR. Adjust column names, table names, types, or DuckDB syntax "
                "while strictly preserving all user-requested WHERE filters, JOINs, and GROUP BY clauses."
            )
        elif attempt == 2:
            strategy = (
                "STRATEGY: FIX SYNTAX AND QUALIFY IDENTIFIERS. Qualify ambiguous columns and fix joins/expressions "
                "without removing or relaxing any user-requested WHERE filters, JOINs, or GROUP BY clauses."
            )
        else:
            strategy = (
                "STRATEGY: RE-PLAN CAREFULLY FROM SCHEMA. Write valid DuckDB SQL that strictly preserves "
                "every filter, join, and grouping requested by the user."
            )

        join_rules = ""
        if prev_error and any(k in prev_error.lower() for k in ["ambiguous", "binder", "missing join", "explosion", "cartesian"]):
            join_rules = (
                "\nJOIN REPAIR RULES:\n"
                "- When querying multiple tables, qualify EVERY column in SELECT, WHERE, GROUP BY, and ORDER BY with its table name (e.g. \"orders\".\"customer_id\").\n"
                "- Always provide explicit JOIN ... ON syntax matching the confirmed foreign keys (e.g. FROM \"orders\" JOIN \"customers\" ON \"orders\".\"customer_id\" = \"customers\".\"customer_id\").\n"
                "- Avoid Cartesian products; ensure all joined tables have proper join equality conditions.\n"
            )

        safe_question = sanitize_prompt_input(question)
        safe_prev_error = redact_sensitive_error(prev_error or "")
        prompt = (
            "You are an expert DuckDB SQL engineer.\n"
            f"Available Database Tables: {tables_str}\n"
            f"Database Schema:\n{schema}\n\n"
            f"{self.few_shot_examples}\n\n"
            f"Current Date: {today_str}\n"
            f"User Question: {safe_question}\n\n"
            f"Previous Attempt Failed With Error:\n{safe_prev_error}\n\n"
            f"{strategy}\n"
            f"{join_rules}\n"
            "RULES:\n"
            "1. Output ONLY the raw SQL query. No markdown backticks, no quotes around the whole block, no conversational text.\n"
            f"2. You MUST ONLY query tables that exist in the database: {tables_str}.\n"
            "3. Dialect: DuckDB only. Quote identifiers with double quotes: \"table_name\".\"column_name\".\n"
            "4. NEVER use SUM() or AVG() on VARCHAR, DATE, TIMESTAMP, or identifier columns. Use COUNT() or COUNT(DISTINCT ...) for identifiers, and SUM()/AVG() only on numerical_measure columns.\n"
            "5. Relative dates: use DuckDB current_date, date_trunc('month', current_date), INTERVAL '1 month'.\n"
            "6. Case-insensitivity: Use ILIKE or LOWER() when filtering text if exact case might differ.\n"
            "7. Single statement only.\n"
            "8. When querying multiple tables, ALWAYS qualify column names with their table name: \"table\".\"column\" and use explicit JOIN ... ON clauses.\n\n"
            "SQL Query:"
        )

        # Use Gemini if configured and available
        if self.sql_backend == "gemini" and self.gemini_api_key:
            try:
                gemini_sql = self._call_gemini(prompt)
                if gemini_sql:
                    return gemini_sql
            except Exception as exc:
                LOGGER.warning("Gemini SQL generation failed: %s; falling back to Ollama", redact_sensitive_error(str(exc)))

        # Default Ollama generation
        try:
            response = self.llm.invoke(prompt)
            content = truncate_model_output(response.content if isinstance(response.content, str) else str(response.content))
            return self._extract_sql(content)
        except Exception as exc:
            LOGGER.warning("Ollama SQL retry generation failed: %s", redact_sensitive_error(str(exc)))
            return ""

    def _call_gemini(self, prompt: str) -> str:
        """Optional stronger backend: direct Google Gemini REST API."""
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.gemini_api_key}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 300},
        }
        res = requests.post(url, json=payload, headers=headers, timeout=20)
        res.raise_for_status()
        data = res.json()
        candidates = data.get("candidates", [])
        if candidates:
            text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            return self._extract_sql(text)
        return ""

    @staticmethod
    def _extract_sql(text: str) -> str:
        """Extract pure SQL query from model response with zero surrounding prose."""
        cleaned = text.strip()
        # Find markdown sql code fence
        match = re.search(r"```(?:sql)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
        if match:
            cleaned = match.group(1).strip()
        else:
            select_match = re.search(r"\b(SELECT|WITH)\b.*", cleaned, re.DOTALL | re.IGNORECASE)
            if select_match:
                cleaned = select_match.group(0).strip()
        # Strip trailing prose after a semicolon if present
        if ";" in cleaned:
            cleaned = cleaned.split(";", 1)[0].strip()
        return cleaned

    @staticmethod
    def _clean_sql_string(sql: str) -> str:
        """Strip markdown code fences and extraneous text."""
        cleaned = re.sub(r"(?is)```(?:sql)?", "", sql).replace("```", "").strip()
        # Strip trailing semicolon and any prose after it
        if ";" in cleaned:
            cleaned = cleaned.split(";", 1)[0].strip()
        return cleaned

    @staticmethod
    def _seems_suspiciously_empty(sql: str) -> bool:
        """Check if query had an equality filter that might have yielded 0 rows due to case-sensitivity."""
        return "=" in sql or "LIKE" in sql.upper()

    def _build_graceful_fallback(
        self,
        question: str,
        last_error: str | None,
        attempts: list[dict[str, Any]],
        plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Produce an informative explanation and helpful alternatives when SQL cannot execute."""
        clean_error = strip_ansi_codes(last_error or "")
        user_tables = self.duckdb_tool.list_user_tables()
        table_cols = self.duckdb_tool.get_table_columns_map()
        plan_tables = (plan or {}).get("tables") or []
        from app.agents.planner import PlannerAgent
        ref_tables = PlannerAgent._resolve_referenced_tables(question, user_tables) or plan_tables
        scoped_tables = [t for t in ref_tables if t in table_cols] or user_tables
        if scoped_tables:
            scoped_cols: list[str] = []
            for t in scoped_tables:
                for c in table_cols.get(t, []):
                    if c not in scoped_cols:
                        scoped_cols.append(c)
            sample_cols = ", ".join(scoped_cols[:8])
        else:
            sample_cols = ", ".join(self.duckdb_tool.get_all_column_names()[:8])

        is_unanswerable = any(
            token in question.lower()
            for token in ("satisfaction", "profit margin", "churn", "net promoter", "inventory")
        )
        if is_unanswerable:
            answer = (
                f"I cannot answer '{question}' because the required metrics or columns do not exist "
                f"in the dataset. Available tables ({', '.join(scoped_tables)}) contain: {sample_cols}."
            )
        else:
            answer = (
                f"I was unable to retrieve data for '{question}'. I tried {len(attempts)} query variations, "
                f"but encountered database error: '{clean_error}'.\n"
                f"Available columns in the dataset include: {sample_cols}."
            )

        return {
            "answer": answer,
            "key_insights": ["The requested data or query could not be resolved against the database schema."],
            "limitations": [f"Database error: {clean_error}" if clean_error else "Query execution failed."],
            "follow_up_questions": [
                f"Show summary statistics for {scoped_tables[0]}" if scoped_tables else "Describe the dataset",
                f"What are the top 5 records in {scoped_tables[0]}?" if scoped_tables else "Show table records",
                "What columns are available in this table?",
            ],
        }
