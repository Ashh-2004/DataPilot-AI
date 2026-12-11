"""Final presentation readiness audit covering all 10 analytical categories and 2 boundary questions."""

from __future__ import annotations

from tests.test_forecasting_and_risk_outlook import _setup_12m_cafe_sales_db
from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent


def test_presentation_readiness_12_questions(tmp_path) -> None:
    tool = _setup_12m_cafe_sales_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    def run_q(q: str):
        p = planner.run({"question": q, "table_name": "dirty_cafe_sales"})
        e = executor.run(p)
        f = analyzer.run({**p, **e})
        return p, e, f

    # 1. Dataset overview & domain
    p1, e1, f1 = run_q("Give me a complete overview of this dataset: row count, column types, key entities, and what each column represents.")
    assert p1["plan"]["intent"] == "dataset_overview"
    assert e1.get("error") is None
    assert "84 records" in f1["answer"] and "8 columns" in f1["answer"]

    # 2. Data quality & missing values
    p2, e2, f2 = run_q("Check the data quality of this dataset: show missing values, duplicate rows, and any columns that need cleaning.")
    assert p2["plan"]["intent"] == "dataset_profile"
    assert "Missing %" in f2["answer"]

    # 3. Numeric descriptive statistics
    p3, e3, f3 = run_q("Summarize the key numeric metrics (count, mean, median, min, max, standard deviation) and describe their distributions or skewness.")
    assert p3["plan"]["intent"] == "descriptive_stats"
    assert e3.get("error") is None
    assert {r["metric"] for r in e3["results"]} == {"quantity", "price_per_unit", "total_spent"}

    # 4. Overall revenue and transaction KPIs
    p4, e4, f4 = run_q("What are the total revenue, transaction count, and average transaction value?")
    assert p4["plan"]["intent"] == "aggregation"
    assert e4.get("error") is None
    row4 = e4["results"][0]
    assert "transaction_count" in row4 and "total_total_spent" in row4 and "avg_total_spent" in row4

    # 5. Product-level revenue ranking
    p5, e5, f5 = run_q("What are the top 10 items by total revenue?")
    assert p5["plan"]["intent"] == "ranking_top_n"
    assert e5.get("error") is None
    assert (f5.get("chart") or {}).get("type") == "bar"

    # 6. Payment-method breakdown
    p6, e6, f6 = run_q("Break down revenue and transaction count by payment method.")
    assert p6["plan"]["intent"] == "categorical_grouping"
    assert e6.get("error") is None
    assert any(r["payment_method"] == "Unknown / NULL" for r in e6["results"])

    # 7. Sales-channel comparison
    p7, e7, f7 = run_q("Compare revenue between Takeaway and In-store.")
    assert p7["plan"]["intent"] == "comparison"
    assert e7.get("error") is None
    assert {r["location"] for r in e7["results"]} == {"Takeaway", "In-store"}

    # 8. Monthly revenue and transaction trends
    p8, e8, f8 = run_q("Show monthly revenue and transaction counts.")
    assert p8["plan"]["intent"] == "time_comparison"
    assert e8.get("error") is None
    assert len(e8["results"]) == 12

    # 9. Anomaly identification and explanation
    p9, e9, f9 = run_q("Show the records responsible for the detected anomalies.")
    assert p9["plan"]["intent"] == "anomaly_check"
    assert e9.get("error") is None
    assert len(e9["results"]) >= 1

    # 10. Business insights and recommendations
    p10, e10, f10 = run_q("Identify the five most important insights and recommend actions.")
    assert p10["plan"]["intent"] == "multi_insight"
    assert e10.get("error") is None
    assert len(f10["key_insights"]) == 5
    assert len(f10["recommendations"]) >= 1

    # 11. Boundary: Unrelated question
    p11, e11, f11 = run_q("I have a phone. Which phone should I buy?")
    assert p11["plan"]["intent"] == "out_of_scope"
    assert e11["final_sql"] is None
    assert "uploaded dataset" in f11["answer"].lower()

    # 12. Boundary: Missing columns
    p12, e12, f12 = run_q("What is the average age and gender distribution of customers in this dataset?")
    assert p12["plan"]["intent"] == "out_of_scope"
    assert e12["final_sql"] is None
    assert "age" in f12["answer"].lower() and "gender" in f12["answer"].lower()
    assert "does not contain" in f12["answer"].lower()
