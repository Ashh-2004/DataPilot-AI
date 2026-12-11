"""End-to-end regression tests for the 8 analytical questions against a Cafe Sales DuckDB table."""

from __future__ import annotations

import duckdb

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool


def _setup_cafe_sales_db(tmp_path) -> DuckDBTool:
    db_path = str(tmp_path / "cafe_sales_reg.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE dirty_cafe_sales (
                transaction_id VARCHAR,
                item VARCHAR,
                quantity INTEGER,
                price_per_unit DOUBLE,
                total_spent DOUBLE,
                payment_method VARCHAR,
                location VARCHAR,
                transaction_date DATE
            );
            INSERT INTO dirty_cafe_sales VALUES
            ('txn_001', 'Coffee',   2, 2.0, 4.0,  'Credit Card',    'Takeaway', DATE '2023-01-10'),
            ('txn_002', 'Cake',     4, 3.0, 12.0, 'Cash',           'In-store', DATE '2023-01-15'),
            ('txn_003', 'Cookie',   4, 1.0, 4.0,  'Credit Card',    'In-store', DATE '2023-02-05'),
            ('txn_004', 'Salad',    2, 5.0, 10.0, NULL,             NULL,       DATE '2023-02-18'),
            ('txn_005', 'Coffee',   2, 2.0, 4.0,  'Digital Wallet', 'In-store', DATE '2023-03-02'),
            ('txn_006', 'Smoothie', 5, 4.0, 20.0, 'Credit Card',    NULL,       DATE '2023-03-11'),
            ('txn_007', NULL,       3, 3.0, 9.0,  NULL,             'Takeaway', DATE '2023-04-06'),
            ('txn_008', 'Sandwich', 4, 4.0, 16.0, 'Cash',           NULL,       DATE '2023-04-20'),
            ('txn_009', 'Tea',      1, 1.5, 1.5,  'Cash',           'Takeaway', DATE '2023-05-03'),
            ('txn_010', 'Juice',    3, 3.0, 9.0,  'Digital Wallet', 'In-store', DATE '2023-05-19'),
            ('txn_011', 'Pastry',   2, 2.5, 5.0,  'Credit Card',    'Takeaway', DATE '2023-06-08'),
            ('txn_012', 'Espresso', 1, 2.5, 2.5,  'Cash',           'In-store', DATE '2023-06-21'),
            ('txn_013', 'Muffin',   2, 3.5, 7.0,  'Digital Wallet', 'Takeaway', DATE '2023-07-04'),
            ('txn_014', 'Latte',    3, 4.5, 13.5, 'Credit Card',    'In-store', DATE '2023-07-15'),
            ('txn_015', 'Bagel',    2, 3.0, 6.0,  'Cash',           'Takeaway', DATE '2023-08-09'),
            ('txn_016', 'Brownie',  1, 3.0, 3.0,  'Digital Wallet', 'In-store', DATE '2023-08-22'),
            ('txn_017', 'Catering', 50, 10.0, 500.0, 'Credit Card', 'In-store', DATE '2023-09-01');
            """
        )
    return DuckDBTool(db_path)


def _run_question(planner: PlannerAgent, executor: ExecutorAgent, analyzer: AnalyzerAgent, question: str, history=None):
    plan_out = planner.run({"question": question, "table_name": "dirty_cafe_sales", "history": history or []})
    exec_out = executor.run(plan_out)
    final_out = analyzer.run({**plan_out, **exec_out})
    return plan_out, exec_out, final_out


def test_eight_analytical_regression_questions(tmp_path) -> None:
    tool = _setup_cafe_sales_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    # 1. Descriptive statistics
    p1, e1, f1 = _run_question(
        planner, executor, analyzer,
        "Summarize the key numeric metrics, including count, mean, median, min, max and standard deviation."
    )
    assert p1["plan"]["intent"] == "descriptive_stats"
    assert e1.get("error") is None
    assert {r["metric"] for r in e1["results"]} == {"quantity", "price_per_unit", "total_spent"}
    assert "median" in f1["answer"].lower() and "std dev" in f1["answer"].lower()

    # 2. Top 10 and bottom 10 items by total revenue
    p2, e2, f2 = _run_question(
        planner, executor, analyzer,
        "Show the top 10 and bottom 10 items by total revenue."
    )
    assert p2["plan"]["intent"] == "ranking_top_bottom"
    assert e2.get("error") is None
    rank_groups = {r["rank_group"] for r in e2["results"]}
    assert rank_groups == {"Top 10", "Bottom 10"}
    assert "ORDER BY" in (e2["final_sql"] or "") and "LIMIT 10" in (e2["final_sql"] or "")

    # 3. Categorical breakdown by payment method
    p3, e3, f3 = _run_question(
        planner, executor, analyzer,
        "Break down revenue and transaction count by payment method."
    )
    assert p3["plan"]["intent"] == "categorical_grouping"
    assert e3.get("error") is None
    pm_values = {r["payment_method"] for r in e3["results"]}
    assert "Credit Card" in pm_values and "Unknown / NULL" in pm_values
    assert all("transaction_count" in r and "total_total_spent" in r for r in e3["results"])

    # 4. Compare revenue between Takeaway and In-store
    p4, e4, f4 = _run_question(
        planner, executor, analyzer,
        "Compare revenue between Takeaway and In-store."
    )
    assert p4["plan"]["intent"] == "comparison"
    assert e4.get("error") is None
    locs = {r["location"] for r in e4["results"]}
    assert locs == {"Takeaway", "In-store"}

    # 5. Monthly revenue and transaction counts
    p5, e5, f5 = _run_question(
        planner, executor, analyzer,
        "Show monthly revenue and transaction counts."
    )
    assert p5["plan"]["intent"] == "time_comparison"
    assert e5.get("error") is None
    assert len(e5["results"]) == 9
    assert all("period" in r and "sum_total_spent" in r and "record_count" in r for r in e5["results"])

    # 6. Five most important insights and recommend actions
    p6, e6, f6 = _run_question(
        planner, executor, analyzer,
        "Identify the five most important insights and recommend actions."
    )
    assert p6["plan"]["intent"] == "multi_insight"
    assert e6.get("error") is None
    assert len(f6["key_insights"]) == 5
    assert len(f6["recommendations"]) >= 1

    # 7. Explain the SQL query used for this answer (with prior turn in history)
    p7, e7, f7 = _run_question(
        planner, executor, analyzer,
        "Explain the SQL query used for this answer.",
        history=[{"question": "Show monthly revenue and transaction counts.", "sql": e5["final_sql"], "table_name": "dirty_cafe_sales"}],
    )
    assert p7["plan"]["intent"] == "explain_sql"
    assert e7["final_sql"] is None
    assert "DATE_TRUNC" in f7["answer"]

    # 8. Show the records responsible for the detected anomalies
    p8, e8, f8 = _run_question(
        planner, executor, analyzer,
        "Show the records responsible for the detected anomalies."
    )
    assert p8["plan"]["intent"] == "anomaly_check"
    assert e8.get("error") is None
    assert len(e8["results"]) >= 1
    assert any(r["anomaly_category"] == "Statistical Outlier (|z| > 3)" and r["transaction_id"] == "txn_017" for r in e8["results"])
    assert "txn_017" in f8["answer"]
