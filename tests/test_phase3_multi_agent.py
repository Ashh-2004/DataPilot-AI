"""Phase 3 tests: Multi-agent analytics engine, SQL guardrails, retry, grounding, and SQL explanation."""

import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.api.main import app
from app.mcp.duckdb_tool import DuckDBTool
from app.services.sql_guardrails import SQLValidationError, validate_sql


def _upload_two_tables(client: TestClient) -> None:
    customers_csv = "customer_id,name,city\nC1,Alice,NYC\nC2,Bob,LA\nC3,Carol,SF\n"
    orders_csv = (
        "order_id,customer_id,order_date,total_amount\n"
        "O1,C1,2024-01-10,100\n"
        "O2,C2,2024-01-20,250\n"
        "O3,C1,2024-02-15,300\n"
        "O4,C3,2024-03-05,400\n"
    )
    files = [
        ("files", ("customers.csv", io.BytesIO(customers_csv.encode("utf-8")), "text/csv")),
        ("files", ("orders.csv", io.BytesIO(orders_csv.encode("utf-8")), "text/csv")),
    ]
    up = client.post("/upload", files=files)
    assert up.status_code == 202
    job = up.json()
    assert client.get(job["status_url"]).json()["status"] == "completed"


def test_invalid_query_rejection_and_duckdb_functions():
    # Forbidden DuckDB file/env functions
    for dangerous_sql in [
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT getenv('API_KEY')",
        "DROP TABLE orders",
    ]:
        with pytest.raises(SQLValidationError):
            validate_sql(dangerous_sql)

    # Unknown / internal metadata table rejection when table_columns provided
    with pytest.raises(SQLValidationError, match="Unknown or unauthorized table"):
        validate_sql(
            "SELECT * FROM _dataset_reports",
            table_columns={"orders": ["order_id", "total_amount"]},
        )

    # CTE alias should still be allowed
    cte_sql = 'WITH recent AS (SELECT "order_id" FROM "orders") SELECT * FROM recent'
    assert "LIMIT" in validate_sql(cte_sql, table_columns={"orders": ["order_id", "total_amount"]})


def test_sql_retry_after_recoverable_error(tmp_path):
    db_path = str(tmp_path / "retry.duckdb")
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text("order_id,total_amount\n1,100\n2,200\n", encoding="utf-8")

    duck = DuckDBTool(db_path)
    duck.load_file(str(csv_path), "orders")
    neo = MagicMock()

    executor = ExecutorAgent(duck, neo)
    # Attempt 1 uses wrong column name "wrong_col"; retry LLM returns valid SQL
    with patch(
        "langchain_ollama.ChatOllama.invoke",
        return_value=SimpleNamespace(content='SELECT SUM("total_amount") AS total FROM "orders"'),
    ):
        out = executor.run({
            "question": "What is the total amount?",
            "plan": {"intent": "aggregation", "sql_hint": 'SELECT SUM("wrong_col") FROM "orders"'},
            "schema_context": duck.schema_context(),
        })

    assert out["error"] is None
    assert out["retry_count"] == 1
    assert len(out["sql_attempts"]) == 2
    assert out["results"][0]["total"] == 300


def test_phase3_aggregation_join_time_followup_and_explain_sql():
    with TestClient(app) as client:
        client.post("/reset")
        _upload_two_tables(client)

        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            # 1. Simple aggregation
            agg_res = client.post("/query", json={"question": "What is the total_amount in orders?"})
            assert agg_res.status_code == 200
            agg_data = agg_res.json()
            assert agg_data["error"] is None
            assert agg_data["plan"]["intent"] == "aggregation"
            assert agg_data["results"][0]["metric_value"] == 1050.0
            assert "recommendations" in agg_data

            # 2. Multi-table JOIN
            join_res = client.post("/query", json={"question": "Show total_amount by city across customers and orders"})
            assert join_res.status_code == 200
            join_data = join_res.json()
            assert join_data["error"] is None
            assert "JOIN" in (join_data["final_sql"] or "").upper()
            assert len(join_data["results"]) == 3

            # 3. Time-based comparison
            time_res = client.post("/query", json={"question": "Show monthly trend of total_amount in orders"})
            assert time_res.status_code == 200
            time_data = time_res.json()
            assert time_data["error"] is None
            assert time_data["plan"]["intent"] == "time_comparison"
            assert len(time_data["results"]) == 3
            assert "increased" in time_data["answer"].lower()

            # 5. Explain SQL
            exp_res = client.post("/query", json={"question": "Explain the SQL for total_amount in orders"})
            assert exp_res.status_code == 200
            exp_data = exp_res.json()
            assert exp_data["sql_explanation"] is not None
            assert "Tables queried" in exp_data["sql_explanation"]

        # 4. Conversational follow-up rewriting
        with patch.object(
            PlannerAgent,
            "_load_cached_metadata",
            return_value=({"row_count": 4, "columns": {}}, {"dataset_type": "sales", "key_entity": "order"}, []),
        ), patch("app.agents.planner.rewrite_followup", return_value="Show total_amount by city for last month") as mock_rw, \
             patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            fu_res = client.post(
                "/query",
                json={
                    "question": "What about last month?",
                    "history": [
                        {"role": "user", "content": "Show total_amount by city"},
                        {"role": "assistant", "content": "NYC: 400, SF: 400, LA: 250"},
                    ],
                },
            )
            assert fu_res.status_code == 200
            assert mock_rw.called
            assert fu_res.json()["original_question"] == "What about last month?"
            assert fu_res.json()["question"] == "Show total_amount by city for last month"

        client.post("/reset")
