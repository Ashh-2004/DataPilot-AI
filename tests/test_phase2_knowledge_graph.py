"""Phase 2 integration tests: schema intelligence, Business Knowledge Graph, and multi-table NL querying."""

import io
from unittest.mock import MagicMock, patch

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agents.planner import PlannerAgent
from app.api.main import app
from app.mcp.neo4j_tool import Neo4jTool
from app.services.schema_profile import build_schema_profile


def test_schema_profile_detects_pk_fk_and_kpis(tmp_path):
    db_path = str(tmp_path / "schema_intel.duckdb")
    orders = pd.DataFrame({
        "order_id": [101, 102, 103, 104],
        "customer_id": ["C1", "C2", "C1", "C3"],
        "total_amount": [120.0, 250.0, 80.0, 310.0],
        "status": ["completed", "pending", "completed", "completed"],
    })
    with duckdb.connect(db_path) as conn:
        conn.register("df_orders", orders)
        conn.execute('CREATE TABLE "orders" AS SELECT * FROM df_orders')

    profile = build_schema_profile(db_path, "orders")
    assert "order_id" in profile["primary_key_candidates"]
    assert "customer_id" in profile["foreign_key_candidates"]
    assert "total_amount" in profile["kpi_candidates"]


def test_neo4j_business_knowledge_graph_creation_retrieval_update_and_delete():
    tool = Neo4jTool("bolt://localhost:7687", "neo4j", "test")
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session
    tool.driver = mock_driver

    customers_df = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3"],
        "customer_name": ["Alice", "Bob", "Carol"],
        "city": ["NYC", "LA", "SF"],
    })
    orders_df = pd.DataFrame({
        "order_id": ["O1", "O2", "O3"],
        "customer_id": ["C1", "C2", "C1"],
        "total_amount": [100.0, 200.0, 150.0],
    })

    res_cust = tool.build_knowledge_graph(customers_df, "customers")
    res_ord = tool.build_knowledge_graph(orders_df, "orders")

    assert "customer_id" in res_cust["primary_keys"]
    assert "Customer" in res_cust["business_entities"]
    assert "order_id" in res_ord["primary_keys"]
    assert "customer_id" in res_ord["foreign_keys"]
    assert "total_amount" in res_ord["kpis"]

    cypher_calls = [c.args[0] for c in mock_session.run.call_args_list]
    assert any("MERGE (d:Dataset" in q and "[:CONTAINS_TABLE]->(t)" in q for q in cypher_calls)
    assert any("MERGE (c:Column" in q and "[:HAS_COLUMN]->(c)" in q for q in cypher_calls)
    assert any("MERGE (be:BusinessEntity" in q and "[:REPRESENTS_ENTITY]->(be)" in q for q in cypher_calls)
    assert any("MERGE (k:KPI" in q and "[:TRACKS_KPI]->(k)" in q for q in cypher_calls)

    # Sync relationships
    rel = {
        "id": "orders.customer_id->customers.customer_id",
        "from_table": "orders",
        "from_column": "customer_id",
        "to_table": "customers",
        "to_column": "customer_id",
        "confidence": 0.95,
        "overlap_ratio": 1.0,
        "cardinality": "many-to-one",
        "status": "confirmed",
    }
    sync_res = tool.sync_relationships([rel])
    assert sync_res["synced_relationships"] == 1
    cypher_calls = [c.args[0] for c in mock_session.run.call_args_list]
    assert any(":REFERENCES" in q for q in cypher_calls)
    assert any(":JOINABLE_WITH" in q for q in cypher_calls)

    # Record query history separately and verify Business KG prompt excludes :Query
    tool.record_query("What is total revenue?", {"intent": "sum_revenue", "sql_hint": "SELECT 1"})
    prompt_ctx = tool.format_business_graph_prompt(["customers", "orders"])
    assert "Business Knowledge Graph Context:" in prompt_ctx
    assert "total_amount" in prompt_ctx
    assert "orders" in prompt_ctx and "customers" in prompt_ctx
    assert "What is total revenue?" not in prompt_ctx

    # Reject relationship removes it from active KG relationships
    tool.sync_relationships([{**rel, "status": "rejected"}])
    ctx_after_reject = tool.get_business_graph_context(["customers", "orders"])
    assert ctx_after_reject["relationships"] == []

    # Delete table removes it from KG
    tool.delete_table_graph("orders")
    ctx_after_del = tool.get_business_graph_context()
    assert "orders" not in ctx_after_del["tables"]
    assert "customers" in ctx_after_del["tables"]

    # Reset clears all business KG nodes
    tool.reset_knowledge_graph()
    assert tool.get_business_graph_context()["tables"] == {}


def test_end_to_end_multi_table_upload_kg_and_query():
    customers_csv = "customer_id,name,city\nC1,Alice,NYC\nC2,Bob,LA\nC3,Carol,SF\n"
    orders_csv = "order_id,customer_id,total_amount\nO1,C1,100\nO2,C2,250\nO3,C1,150\n"

    files = [
        ("files", ("customers.csv", io.BytesIO(customers_csv.encode("utf-8")), "text/csv")),
        ("files", ("orders.csv", io.BytesIO(orders_csv.encode("utf-8")), "text/csv")),
    ]

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files=files)
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        # Verify Neo4jTool Business KG has both tables and discovered relationship
        kg_ctx = app.state.datapilot.neo4j_tool.get_business_graph_context(["customers", "orders"])
        assert set(kg_ctx["tables"].keys()) == {"customers", "orders"}
        assert len(kg_ctx["relationships"]) >= 1

        # Query both tables using natural language (force heuristic join fallback so test runs offline)
        with patch("langchain_ollama.ChatOllama.invoke", side_effect=RuntimeError("offline")):
            q_res = client.post(
                "/query",
                json={"question": "Show total_amount by city across customers and orders"},
            )
            assert q_res.status_code == 200
            payload = q_res.json()
            assert payload["error"] is None
            assert "JOIN" in (payload.get("final_sql") or "").upper()
            assert len(payload["results"]) == 2
            assert any(str(r.get("city", "")).upper() == "NYC" for r in payload["results"])

        client.post("/reset")
