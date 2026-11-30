"""Phase 21 targeted tests: number-word previews, schema lookup, chat rendering, and follow-up context."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.planner import PlannerAgent
from app.api.main import app
from app.services.query_rewriter import rewrite_followup


def test_number_words_one_through_ten_and_larger_values():
    table_cols = {"sales": ["order_id", "amount", "region"], "customers": ["customer_id", "name"]}
    cases = [
        ("Show the first one record of sales", 1),
        ("Show the first two records of sales", 2),
        ("Show the first three records of sales", 3),
        ("Show the first four records of sales", 4),
        ("Show the first five records of sales", 5),
        ("Show the first six records of sales", 6),
        ("Show the first seven records of sales", 7),
        ("Show the first eight records of sales", 8),
        ("Show the first nine records of sales", 9),
        ("Show the first ten rows from customers", 10),
        ("Display the first twenty records of sales", 20),
        ("Show the first twenty-five records of sales", 25),
        ("Show the first 7 records of sales", 7),
    ]
    for q, expected_limit in cases:
        plan = PlannerAgent._deterministic_plan(q, ["sales", "customers"], table_cols)
        assert plan is not None, f"Expected deterministic plan for: {q}"
        assert plan["intent"] == "table_preview"
        assert f"LIMIT {expected_limit}" in plan["sql_hint"]


def test_deterministic_schema_lookup_existing_and_nonexistent(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "schema21.duckdb"))
    with TestClient(app) as client:
        with patch("app.services.domain_classifier.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            up = client.post(
                "/upload",
                files={"file": ("sales.csv", b"order_id,amount,region\n1,100,north\n", "text/csv")},
            )
            assert up.status_code == 202
            job_id = up.json()["job_id"]
            assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"

        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            for q in ("Show the schema of sales", "What columns are in sales?", "Describe the sales table"):
                res = client.post("/query", json={"question": q, "history": []})
                assert res.status_code == 200
                data = res.json()
                assert data["error"] is None
                assert data["plan"]["intent"] == "schema_lookup"
                assert "order_id" in data["answer"] and "amount" in data["answer"]
                assert data["final_sql"] is None

            missing_res = client.post("/query", json={"question": "Show the schema of nonexistent_tbl", "history": []})
            assert missing_res.status_code == 200
            missing_data = missing_res.json()
            assert missing_data["plan"]["intent"] == "clarification_needed"
            assert "nonexistent_tbl" in missing_data["answer"]


def test_streamlit_chat_rendering_and_reopen_contracts():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    ast.parse(src)

    # Chat stores and safely guards optional fields
    for field in ("sql_explanation", "recommendations", "limitations", "anomaly_details"):
        assert field in src
    assert 'h_item["final_sql"]' in src
    assert '"final_sql": item.get("generated_sql")' in src
    assert '"sql_explanation": item.get("sql_explanation")' in src


def test_followup_context_preserves_sql_and_table_safely():
    captured: list[str] = []

    class _FakeLLM:
        def invoke(self, prompt: str):
            captured.append(prompt)
            return SimpleNamespace(content="What is the total amount for east in sales?")

    history = [
        {"role": "user", "content": "Show total amount for north"},
        {
            "role": "assistant",
            "content": "Total is 500.",
            "final_sql": 'SELECT SUM("amount") FROM "sales" WHERE "region" = \'north\'',
            "table_name": "sales",
        },
    ]
    rewritten = rewrite_followup("What about east?", history, _FakeLLM())
    assert rewritten == "What is the total amount for east in sales?"
    assert "previous_sql_context" in captured[0]
    assert "sales" in captured[0]
