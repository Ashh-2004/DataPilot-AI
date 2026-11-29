"""Phase 16 regression tests: AI chat deterministic routing, SQL endpoint, ID-column exclusion, and Streamlit chart keys."""

import io
import os
import re
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agents.analyzer import AnalyzerAgent
from app.api.main import app
from app.services.dashboard import compute_kpi_cards, recommend_chart_spec


def _auth_headers() -> dict[str, str]:
    key = os.getenv("DATAPILOT_API_KEY", "").strip()
    return {"X-API-Key": key} if key else {}


def _admin_headers() -> dict[str, str]:
    key = (os.getenv("DATAPILOT_ADMIN_KEY", "") or os.getenv("DATAPILOT_API_KEY", "")).strip()
    return {"X-API-Key": key} if key else {}


def _seed_sales_and_customers(client: TestClient) -> None:
    sales_csv = (
        "customer_id,order_id,amount,order_date,region\n"
        "101,1001,500,2026-01-01,south\n"
        "102,1002,750,2026-01-02,north\n"
        "103,1003,1200,2026-01-03,east\n"
        "101,1004,300,2026-01-04,south\n"
        "104,1005,950,2026-01-05,west\n"
        "102,1006,400,2026-01-06,north\n"
    )
    customers_csv = (
        "customer_id,name,city\n"
        "101,Alice,Chennai\n"
        "102,Bob,Delhi\n"
        "103,Carol,Kolkata\n"
        "104,Dave,Mumbai\n"
    )
    files = [
        ("files", ("sales.csv", io.BytesIO(sales_csv.encode("utf-8")), "text/csv")),
        ("files", ("customers.csv", io.BytesIO(customers_csv.encode("utf-8")), "text/csv")),
    ]
    up = client.post("/upload", files=files, headers=_auth_headers())
    assert up.status_code == 202
    job = up.json()
    assert client.get(job["status_url"], headers=_auth_headers()).json()["status"] == "completed"


def test_deterministic_chat_routing_and_accuracy(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "chat_routing.duckdb"))

    with TestClient(app) as client:
        client.post("/reset", headers=_admin_headers())
        _seed_sales_and_customers(client)

        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            # 1. Table preview: first 5 records
            r1 = client.post(
                "/query",
                headers=_auth_headers(),
                json={"question": "Show me the first 5 records of sales table.", "history": []},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["error"] is None
            assert d1["plan"]["intent"] == "table_preview"
            assert d1["final_sql"] == 'SELECT * FROM "sales" LIMIT 5'
            assert len(d1["results"]) == 5
            assert d1["chart"] is None
            assert "customer_id increased" not in d1["answer"]

            # 2. Record count
            r2 = client.post(
                "/query",
                headers=_auth_headers(),
                json={"question": "How many records are in sales?", "history": []},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["error"] is None
            assert d2["final_sql"] == 'SELECT COUNT(*) AS total_records FROM "sales"'
            assert d2["results"] == [{"total_records": 6}]
            assert "6" in d2["answer"]

            # 3. Total sales amount
            r3 = client.post(
                "/query",
                headers=_auth_headers(),
                json={"question": "What is the total sales amount?", "history": []},
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["error"] is None
            assert d3["final_sql"] == 'SELECT SUM("amount") AS total_sales FROM "sales"'
            assert d3["results"] == [{"total_sales": 4100.0}]
            assert "4,100" in d3["answer"]

            # 4. Group by region
            r4 = client.post(
                "/query",
                headers=_auth_headers(),
                json={"question": "Show sales by region.", "history": []},
            )
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["error"] is None
            assert 'GROUP BY "region"' in d4["final_sql"]
            assert 'ORDER BY revenue DESC' in d4["final_sql"]
            by_reg = {row["region"]: row["revenue"] for row in d4["results"]}
            assert by_reg == {"north": 1150.0, "east": 1200.0, "west": 950.0, "south": 800.0}

            # 5. Ambiguous table name asks for clarification
            r5 = client.post(
                "/query",
                headers=_auth_headers(),
                json={"question": "Show me the first 5 records", "history": []},
            )
            assert r5.status_code == 200
            d5 = r5.json()
            assert d5["plan"]["intent"] == "clarification_needed"
            assert "sales" in d5["answer"] and "customers" in d5["answer"]


def test_sql_endpoint_and_guardrails(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "sql_endpoint.duckdb"))

    with TestClient(app) as client:
        client.post("/reset", headers=_admin_headers())
        _seed_sales_and_customers(client)

        # Valid JOIN query
        res = client.post(
            "/sql",
            headers=_auth_headers(),
            json={
                "sql": (
                    'SELECT c.name, SUM(s.amount) AS total_spent '
                    'FROM "sales" s JOIN "customers" c ON s.customer_id = c.customer_id '
                    'GROUP BY c.name ORDER BY total_spent DESC'
                )
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["row_count"] == 4
        assert body["results"][0]["name"].lower() == "carol"
        assert body["results"][0]["total_spent"] == 1200.0

        # Forbidden DDL/DML/functions rejected
        bad = client.post("/sql", headers=_auth_headers(), json={"sql": "DROP TABLE sales"})
        assert bad.status_code == 422
        bad2 = client.post("/sql", headers=_auth_headers(), json={"sql": "SELECT * FROM read_csv_auto('/etc/passwd')"})
        assert bad2.status_code == 422
        bad3 = client.post("/sql", headers=_auth_headers(), json={"sql": "SELECT 1; SELECT 2"})
        assert bad3.status_code == 422


def test_identifier_columns_excluded_from_measures():
    df = pd.DataFrame({
        "customer_id": [101, 102, 103],
        "order_id": [1001, 1002, 1003],
        "amount": [500.0, 750.0, 1200.0],
        "region": ["south", "north", "east"],
    })
    cards = compute_kpi_cards(df)
    labels = [c["label"] for c in cards]
    assert "Total amount" in labels
    assert "Total customer_id" not in labels

    chart = recommend_chart_spec(df.to_dict(orient="records"), list(df.columns))
    assert chart is not None
    assert chart["y"] == "amount"

    prof = AnalyzerAgent._profile(df.to_dict(orient="records"), list(df.columns))
    assert "amount" in prof["numeric_summary"]
    assert "customer_id" not in prof["numeric_summary"]
    assert "order_id" not in prof["numeric_summary"]


def test_all_streamlit_plotly_charts_have_unique_keys():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    calls: list[tuple[int, str]] = []
    for i, line in enumerate(lines, 1):
        if ("plotly_chart(" in line or "render_plotly_chart(" in line) and not line.strip().startswith("def "):
            block = "\n".join(lines[i - 1 : min(len(lines), i + 6)])
            assert "key=" in block or "**kwargs" in block, f"Missing key= on chart at line {i}: {line}"
            calls.append((i, line.strip()))
    assert len(calls) >= 10
