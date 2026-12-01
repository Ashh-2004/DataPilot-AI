"""Phase 32 regression tests covering all 17 evaluation suite fixes."""

from pathlib import Path
from unittest.mock import MagicMock

import duckdb
import pandas as pd
import pytest

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool
from app.services.cleaning import preview_clean_dataset
from app.services.dashboard import recommend_chart_spec
from app.services.schema_profile import build_schema_profile
from app.services.sql_guardrails import SQLValidationError, strip_ansi_codes, validate_sql


def _create_dirty_db(tmp_path: Path) -> tuple[DuckDBTool, str]:
    """Create a multi-table DuckDB database with orders_dirty, customers_dirty, and products_dirty."""
    db_path = str(tmp_path / "eval.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE orders_dirty (
                order_id VARCHAR,
                customer_id VARCHAR,
                product VARCHAR,
                order_date VARCHAR,
                quantity INTEGER,
                unit_price DOUBLE,
                discount DOUBLE,
                revenue DOUBLE,
                status VARCHAR
            )
            """
        )
        rows = [
            ("ORD-001", "CUST-1", "Laptop Pro", "2025-01-15T10:30:00", 1, 1000.0, 0.0, 1000.0, "completed"),
            ("ORD-002", "CUST-1", " laptop pro ", "2025-01-20T12:00:00", 2, 1000.0, 0.0, 2000.0, "completed"),
            ("ORD-003", "CUST-2", "Mouse", "2025-02-01", 1, 50.0, 0.0, 50.0, "refunded"),
            ("ORD-004", "CUST-999", "Keyboard", "bad-date-value", -1, 100.0, 0.0, -100.0, "pending"),
            ("ORD-005", "CUST-2", "Monitor", "2099-12-31T00:00:00", 1, 300.0, 0.0, 300.0, None),
            ("ORD-006", "CUST-3", "Laptop Pro", "2025-02-10T09:00:00", 999, 65000.0, 0.0, 64935000.0, "completed"),
            ("ORD-006", "CUST-3", "Laptop Pro", "2025-02-10T09:00:00", 1, 1000.0, 0.0, 1000.0, "completed"),
        ]
        # Add 15 normal rows so Z-score > 3 triggers cleanly on 999 / 64935000
        for i in range(10, 25):
            rows.append(
                (f"ORD-{i:03d}", "CUST-1", "Mouse", "2025-01-25T08:00:00", 1, 50.0, 0.0, 50.0, "completed")
            )
        conn.executemany(
            "INSERT INTO orders_dirty VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            """
            CREATE TABLE customers_dirty (
                customer_id VARCHAR,
                customer_name VARCHAR,
                region VARCHAR
            )
            """
        )
        conn.execute(
            "INSERT INTO customers_dirty VALUES ('CUST-1', 'Alice', 'North'), ('CUST-2', 'Bob', 'South')"
        )
        conn.execute(
            """
            CREATE TABLE products_dirty (
                product_id VARCHAR,
                sku_code VARCHAR,
                raw_price VARCHAR
            )
            """
        )
        conn.execute(
            "INSERT INTO products_dirty VALUES ('P1', 'SKU-1', '199.99'), ('P2', 'SKU-2', 'N/A')"
        )

    tool = DuckDBTool(db_path)
    tool.save_relationship({
        "from_table": "orders_dirty",
        "from_column": "customer_id",
        "to_table": "customers_dirty",
        "to_column": "customer_id",
        "status": "confirmed",
        "confidence": 1.0,
    })
    return tool, db_path


def _make_planner(tool: DuckDBTool) -> PlannerAgent:
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    planner.llm = MagicMock()
    planner.rewriter_llm = MagicMock()
    return planner


def _make_executor(tool: DuckDBTool) -> ExecutorAgent:
    neo4j = MagicMock()
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=neo4j)
    executor.llm = MagicMock()
    return executor


def _make_analyzer() -> AnalyzerAgent:
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")
    analyzer.llm = MagicMock()
    return analyzer


# 1. Dataset profiling intent routing
def test_01_dataset_profiling_routes_to_schema_profile(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Profile orders_dirty: missing values, duplicates, data types and unique values"})
    plan = res["plan"]
    assert plan["intent"] == "dataset_profile"
    assert plan["tables"] == ["orders_dirty"]
    assert plan["sql_hint"] == ""
    assert "LEFT JOIN" not in res["schema_context"]
    assert plan["profile_data"]["row_count"] == 22
    assert plan["profile_data"]["duplicate_rows"] >= 0


# 2. Dataset cleaning dry-run without mutating SQL
def test_02_dataset_cleaning_dry_run_no_delete(tmp_path):
    tool, db_path = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Clean the orders_dirty dataset"})
    plan = res["plan"]
    assert plan["intent"] == "dataset_cleaning_preview"
    assert plan["sql_hint"] == ""
    preview = plan["cleaning_preview"]
    assert preview["dry_run"] is True
    assert preview["rows_before"] == 22
    assert len(preview["before_preview"]) > 0
    assert len(preview["after_preview"]) > 0

    # Verify DuckDB table was NOT mutated
    with duckdb.connect(db_path) as conn:
        count = conn.execute('SELECT COUNT(*) FROM "orders_dirty"').fetchone()[0]
    assert count == 22

    # Verify Executor & Analyzer preserve dry-run without running DELETE
    executor = _make_executor(tool)
    exec_out = executor.run(res)
    assert exec_out["error"] is None
    assert "Dry-Run Cleaning Preview" in exec_out["answer"]


# 3. Value-level formatting check does not short-circuit on "columns"
def test_03_formatting_check_not_short_circuited_by_columns(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Which columns have inconsistent formatting in orders_dirty?"})
    plan = res["plan"]
    assert plan["intent"] == "formatting_check"
    findings = plan["formatting_findings"]
    flagged_cols = {f["column"] for f in findings}
    assert "product" in flagged_cols  # 'Laptop Pro' vs ' laptop pro '


# 4. Schema context strictly scoped to referenced table
def test_04_schema_context_scoped_to_referenced_table(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "What are the top 5 products by revenue in orders_dirty?"})
    assert "Table: orders_dirty" in res["schema_context"]
    assert "customers_dirty" not in res["schema_context"]
    assert "products_dirty" not in res["schema_context"]


# 5. Enforce SQL-only output and read-only guardrails
def test_05_sql_only_output_and_readonly_guardrails(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    extracted = ExecutorAgent._extract_sql("Here is the SQL:\n```sql\nSELECT * FROM orders_dirty LIMIT 5;\n```\nHope this helps!")
    assert extracted == "SELECT * FROM orders_dirty LIMIT 5"
    with pytest.raises(SQLValidationError):
        validate_sql('DELETE FROM "orders_dirty" WHERE order_id = \'ORD-001\'')


# 6. Top-N product queries map dimension and metric correctly
def test_06_top_n_products_by_revenue_sql(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "What are the top 5 products by revenue in orders_dirty?"})
    sql = res["plan"]["sql_hint"]
    assert 'GROUP BY "product"' in sql
    assert 'GROUP BY "revenue"' not in sql
    assert 'SUM("revenue")' in sql
    assert "ORDER BY total_revenue DESC" in sql
    assert "LIMIT 5" in sql
    rows = tool.execute_read_only(sql)
    assert len(rows) > 0


# 7. Date validity check uses TRY_CAST / IS NULL / > CURRENT_TIMESTAMP
def test_07_date_validity_check_sql(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Find invalid dates in orders_dirty"})
    sql = res["plan"]["sql_hint"]
    assert "date_trunc('month', current_date)" not in sql.lower()
    assert 'TRY_CAST("order_date" AS TIMESTAMP) IS NULL' in sql
    assert 'TRY_CAST("order_date" AS TIMESTAMP) > CURRENT_TIMESTAMP' in sql
    rows = tool.execute_read_only(sql)
    order_ids = {r["order_id"] for r in rows}
    assert "ORD-004" in order_ids  # 'bad-date-value'
    assert "ORD-005" in order_ids  # '2099-12-31'


# 8. Comprehensive anomaly & suspicious record detection
def test_08_comprehensive_anomaly_detection_sql(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Find anomalous or suspicious records in orders_dirty"})
    sql = res["plan"]["sql_hint"]
    assert '"order_id"' in sql
    assert "< 0" in sql
    assert "IS NULL" in sql
    assert "NOT IN ('completed', 'refunded')" in sql
    assert "HAVING COUNT(*) > 1" in sql
    assert "> 3" in sql
    rows = tool.execute_read_only(sql)
    order_ids = {r["order_id"] for r in rows}
    assert "ORD-004" in order_ids  # negative qty/rev + pending
    assert "ORD-005" in order_ids  # status IS NULL
    assert "ORD-006" in order_ids  # duplicate + Z-score > 3 outlier (999 / 64935000)


# 9. Standardization queries aggregate raw vs normalized with row counts
def test_09_standardization_query_aggregated(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Standardize product names in orders_dirty"})
    sql = res["plan"]["sql_hint"]
    assert "LOWER(TRIM(" in sql
    assert "GROUP BY" in sql
    assert "COUNT(*) AS row_count" in sql
    rows = tool.execute_read_only(sql)
    assert len(rows) < 22


# 10. Avoid unnecessary INNER JOINs on single-table queries
def test_10_avoid_unnecessary_inner_joins(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    plan = planner._validate_and_repair_plan(
        {
            "intent": "aggregation",
            "tables": ["orders_dirty", "customers_dirty"],
            "joins": [],
            "sql_hint": 'SELECT COUNT(*) AS cnt FROM "orders_dirty"',
        },
        user_tables=["orders_dirty", "customers_dirty"],
        all_columns=[],
    )
    assert plan["joins"] == []
    assert "JOIN" not in plan["sql_hint"].upper()


# 11. Comparison queries include COUNT(*), SUM, and AVG
def test_11_comparison_query_includes_count_sum_avg(tmp_path):
    tool, _ = _create_dirty_db(tmp_path)
    planner = _make_planner(tool)
    res = planner.run({"question": "Compare completed vs refunded orders in orders_dirty"})
    sql = res["plan"]["sql_hint"]
    assert "COUNT(*)" in sql
    assert 'SUM("revenue")' in sql
    assert 'AVG("revenue")' in sql
    rows = tool.execute_read_only(sql)
    assert len(rows) == 2


# 12. Strip ANSI escape codes from SQL parser and DuckDB errors
def test_12_strip_ansi_escape_codes(tmp_path):
    raw = "\x1b[4mvalues\x1b[0m syntax error near \x1b[31mDELETE\x1b[0m"
    assert strip_ansi_codes(raw) == "values syntax error near DELETE"
    tool, _ = _create_dirty_db(tmp_path)
    executor = _make_executor(tool)
    fb = executor._build_graceful_fallback("bad query", raw, [{"attempt": 1}])
    assert "\x1b" not in fb["answer"]
    assert "4mvalues" not in fb["answer"]


# 13. ISO-8601 datetime string detection during profiling
def test_13_iso_datetime_profiling_prevents_false_warning(tmp_path):
    tool, db_path = _create_dirty_db(tmp_path)
    prof = build_schema_profile(db_path, "orders_dirty")
    assert "order_date" in prof["datetime_cols"]
    warnings = PlannerAgent._detect_ambiguities(
        "Show monthly revenue over time in orders_dirty",
        ["orders_dirty"],
        {"orders_dirty": ["order_date", "revenue"]},
        prof,
    )
    assert not any("no datetime column was profiled" in w for w in warnings)


# 14. Disable meta-statistics on aggregated outputs
def test_14_disable_meta_stats_on_aggregated_outputs():
    analyzer = _make_analyzer()
    analyzer.llm.invoke.side_effect = RuntimeError("offline")
    out = analyzer.run({
        "question": "Count orders by status",
        "results": [{"status": "completed", "cnt": 56}, {"status": "refunded", "cnt": 1}],
        "columns": ["status", "cnt"],
        "final_sql": 'SELECT "status", COUNT(*) AS cnt FROM "orders_dirty" GROUP BY "status"',
        "is_aggregated": True,
        "plan": {"intent": "comparison", "tables": ["orders_dirty"], "is_aggregated": True},
    })
    assert "28.5" not in out["answer"]
    assert "only one data point" not in out["answer"].lower()


# 15. Post-SQL narration & recommendation guardrails
def test_15_narration_and_recommendation_guardrails():
    sanitized = AnalyzerAgent._sanitize_narration(
        "You can run DELETE FROM orders_dirty WHERE order_id IN (1, 2). Total is $100. | col1 | col2 | | --- | --- | | a | b |",
        has_currency_meta=False,
    )
    assert "DELETE FROM" not in sanitized
    assert "QUALIFY ROW_NUMBER()" in sanitized
    assert "$100" not in sanitized
    assert "|\n|" in sanitized

    analyzer = _make_analyzer()
    zero_res = analyzer._build_grounded_analysis(
        question="Zero metric",
        results=[{"product": "A", "rev": 0.0}, {"product": "B", "rev": 0.0}],
        columns=["product", "rev"],
        plan={"intent": "exploratory_query"},
        state={},
        anomaly_result={},
    )
    assert not any("leads" in r.lower() for r in zero_res["recommendations"])

    neg_res = analyzer._build_grounded_analysis(
        question="Negative metric",
        results=[{"product": "A", "rev": -100.0}, {"product": "B", "rev": -50.0}],
        columns=["product", "rev"],
        plan={"intent": "exploratory_query"},
        state={},
        anomaly_result={},
    )
    assert any("lowest/anomalous" in r.lower() for r in neg_res["recommendations"])
    assert not any("leads" in r.lower() for r in neg_res["recommendations"])


# 16. Honor explicit chart types & suppress 1x1 scalar KPIs
def test_16_chart_spec_explicit_types_and_scalar_kpi_suppression():
    kpi_spec = recommend_chart_spec([{"total_revenue": 12345.67}], ["total_revenue"], question="Total revenue")
    assert kpi_spec is None

    line_spec = recommend_chart_spec(
        [{"product": "A", "rev": 100}, {"product": "B", "rev": 200}],
        ["product", "rev"],
        question="Show a line chart of revenue by product",
    )
    assert line_spec is not None
    assert line_spec["chart_type"] == "line"


# 17. Frontend SmartChart & DataTable fixes present
def test_17_frontend_smartchart_and_datatable_fixes():
    root = Path(__file__).resolve().parent.parent
    dt_src = (root / "frontend/src/components/data/DataTable.tsx").read_text(encoding="utf-8")
    sc_src = (root / "frontend/src/components/charts/SmartChart.tsx").read_text(encoding="utf-8")
    assert 'val === ""' in dt_src
    assert "keySet" in dt_src
    assert "isScalarKpi" in sc_src
    assert "xAxisInterval" in sc_src
    assert "isoMatch" in sc_src
