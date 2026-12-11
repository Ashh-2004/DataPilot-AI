"""Regression tests for time-series forecasting, risk outlook, segment attention, and forecast explanation."""

from __future__ import annotations

import duckdb

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool


def _setup_12m_cafe_sales_db(tmp_path) -> DuckDBTool:
    db_path = str(tmp_path / "cafe_12m.duckdb")
    rows = []
    idx = 1
    for m in range(1, 13):
        # Coffee grows/steady; Smoothie declines sharply in H2; NULL payment_method/location present
        for _ in range(4):
            rows.append((f"txn_{idx:03d}", "Coffee", 2, 3.0, 6.0, "Credit Card", "In-store", f"2023-{m:02d}-05"))
            idx += 1
        smoothie_qty = 4 if m <= 6 else 1
        for _ in range(3 if m <= 6 else 1):
            rows.append((f"txn_{idx:03d}", "Smoothie", smoothie_qty, 4.0, float(smoothie_qty * 4.0), "Cash", "Takeaway", f"2023-{m:02d}-12"))
            idx += 1
        rows.append((f"txn_{idx:03d}", "Salad", 2, 5.0, 10.0, None, None, f"2023-{m:02d}-20"))
        idx += 1

    with duckdb.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE dirty_cafe_sales ("
            "transaction_id VARCHAR, item VARCHAR, quantity INTEGER, price_per_unit DOUBLE, "
            "total_spent DOUBLE, payment_method VARCHAR, location VARCHAR, transaction_date DATE);"
        )
        conn.executemany(
            "INSERT INTO dirty_cafe_sales VALUES (?, ?, ?, ?, ?, ?, ?, CAST(? AS DATE))",
            rows,
        )
    return DuckDBTool(db_path)


def _run_q(planner: PlannerAgent, executor: ExecutorAgent, analyzer: AnalyzerAgent, q: str):
    p = planner.run({"question": q, "table_name": "dirty_cafe_sales"})
    e = executor.run(p)
    f = analyzer.run({**p, **e})
    return p, e, f


def test_forecasting_and_risk_regression_questions(tmp_path) -> None:
    tool = _setup_12m_cafe_sales_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    # Combined prompt question
    p0, e0, f0 = _run_q(
        planner, executor, analyzer,
        "Based on historical patterns, what is the short-term forecast or risk outlook, and which segments or entities need attention?",
    )
    assert p0["plan"]["intent"] == "forecast_and_risk"
    assert e0.get("error") is None
    assert e0["forecast_result"]["status"] == "completed"
    assert len(e0["forecast_result"]["forecast"]) == 3
    assert "Short-Term Forecast" in f0["answer"]
    assert "Risk Outlook" in f0["answer"]
    assert "Segments / Entities Needing Attention" in f0["answer"]
    assert "2023-01-01" in f0["answer"]

    # 1. Forecast revenue for the next three months
    p1, e1, f1 = _run_q(planner, executor, analyzer, "Forecast revenue for the next three months.")
    assert p1["plan"]["intent"] == "forecast_and_risk"
    assert e1["forecast_result"]["status"] == "completed"
    assert len(e1["forecast_result"]["forecast"]) == 3
    assert "RidgeTrendSeasonal" in f1["answer"]

    # 2. What is the short-term business outlook?
    p2, e2, f2 = _run_q(planner, executor, analyzer, "What is the short-term business outlook?")
    assert p2["plan"]["intent"] == "forecast_and_risk"
    assert e2["forecast_result"]["status"] == "completed"
    assert "Historical Performance Summary" in f2["answer"]

    # 3. Which products are showing declining revenue?
    p3, e3, f3 = _run_q(planner, executor, analyzer, "Which products are showing declining revenue?")
    assert p3["plan"]["intent"] == "segment_attention"
    assert e3.get("error") is None
    assert "Smoothie" in f3["answer"]

    # 4. Which payment methods and locations need attention?
    p4, e4, f4 = _run_q(planner, executor, analyzer, "Which payment methods and locations need attention?")
    assert p4["plan"]["intent"] == "segment_attention"
    assert e4.get("error") is None
    dims = {r["dimension"] for r in e4["results"]}
    assert "payment_method" in dims and "location" in dims
    assert "Unknown / NULL" in f4["answer"]

    # 5. What risks do you see based on historical patterns?
    p5, e5, f5 = _run_q(planner, executor, analyzer, "What risks do you see based on historical patterns?")
    assert p5["plan"]["intent"] == "forecast_and_risk"
    assert "Observed Historical Risks" in f5["answer"]
    assert "Model-Predicted Risks" in f5["answer"]
    assert "Statistical Anomalies" in f5["answer"]

    # 6. Explain how the forecast was generated
    p6, e6, f6 = _run_q(planner, executor, analyzer, "Explain how the forecast was generated.")
    assert p6["plan"]["intent"] == "explain_forecast"
    assert e6["final_sql"] is None
    assert "Ridge" in f6["answer"] and "Chronological" in f6["answer"]
