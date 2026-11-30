"""Phase 18 targeted security regression tests: DuckDB read-only, SQL guardrails, redaction, and LLM timeouts."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import duckdb
from fastapi.testclient import TestClient
import pytest

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.api.main import app
from app.mcp.duckdb_tool import DuckDBTool
from app.services.agent_security import redact_sensitive_error
from app.services.sql_guardrails import SQLValidationError, validate_sql


def _make_db(tmp_path) -> DuckDBTool:
    db_path = str(tmp_path / "sec18.duckdb")
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text("order_id,status,amount\n1,IMPORT,100\n2,EXPORT,200\n", encoding="utf-8")
    duck = DuckDBTool(db_path)
    duck.load_file(str(csv_path), "orders")
    return duck


def test_duckdb_read_only_connection_blocks_writes_and_external_access(tmp_path):
    duck = _make_db(tmp_path)
    assert duck.execute_read_only('SELECT COUNT(*) AS cnt FROM "orders"') == [{"cnt": 2}]
    assert duck.explain_query('SELECT * FROM "orders"') is None

    with duck._connect_read_only() as conn:
        with pytest.raises(duckdb.Error):
            conn.execute("CREATE TABLE hacked (x INT)")
        with pytest.raises(duckdb.Error):
            conn.execute(f"SELECT * FROM read_csv_auto('{tmp_path / 'orders.csv'}')")


def test_sql_guardrails_block_bypass_functions_dos_and_unsafe_limits():
    allowed = {"orders": ["order_id", "status", "amount"]}

    for bad_sql in [
        "SELECT * FROM sniff_csv('secret.csv')",
        "SELECT * FROM read_csv_objects('secret.csv')",
        "SELECT repeat('A', 10000000)",
        "SELECT * FROM generate_series(1, 10000000)",
        "SELECT * FROM range(1, 10000000)",
        "SELECT * FROM orders LIMIT 100000 + 1",
        "SELECT * FROM orders LIMIT (SELECT 999999)",
        "SELECT * FROM orders LIMIT -5",
        "SELECT * FROM orders; DROP TABLE orders",
        "DROP TABLE orders",
    ]:
        with pytest.raises(SQLValidationError):
            validate_sql(bad_sql, table_columns=allowed)

    # Empty table_columns ({}) must still enforce allowlist and reject unknown tables
    with pytest.raises(SQLValidationError, match="Unknown or unauthorized table"):
        validate_sql("SELECT * FROM orders", table_columns={})

    # Legitimate SELECT with keyword-like string literal must NOT be rejected
    ok_sql = validate_sql("SELECT * FROM orders WHERE status = 'IMPORT'", table_columns=allowed)
    assert "'IMPORT'" in ok_sql
    assert "LIMIT" in ok_sql.upper()


def test_redact_sensitive_error_and_api_error_responses(tmp_path, monkeypatch):
    raw = (
        "Connection failed for bolt://neo4j:supersecret@db:7687 "
        "with Authorization Bearer tok_abc123 at D:\\Projects\\DataPilot\\data\\datapilot.duckdb"
    )
    redacted = redact_sensitive_error(raw)
    assert "supersecret" not in redacted
    assert "tok_abc123" not in redacted
    assert "D:\\Projects" not in redacted
    assert "[REDACTED]" in redacted
    assert "[PATH]" in redacted

    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "api_sec18.duckdb"))
    with TestClient(app) as client:
        with patch.object(
            DuckDBTool,
            "get_table_columns_map",
            return_value={"orders": ["order_id", "amount"]},
        ), patch.object(
            DuckDBTool,
            "execute_read_only",
            side_effect=RuntimeError("bolt://neo4j:topsecret@host:7687 failed at /app/data/datapilot.duckdb"),
        ):
            res = client.post("/sql", json={"sql": 'SELECT "order_id" FROM "orders"'})
            assert res.status_code == 422
            detail = res.json()["detail"]
            assert "topsecret" not in detail
            assert "/app/data" not in detail
            assert "[REDACTED]" in detail


def test_llm_timeouts_configured_and_timeout_handled_gracefully(tmp_path):
    duck = _make_db(tmp_path)
    planner = PlannerAgent(duck, "llama3.2", "http://localhost:11434")
    executor = ExecutorAgent(duck, MagicMock(), "llama3.2", "http://localhost:11434")
    analyzer = AnalyzerAgent("llama3.2", "http://localhost:11434", "")

    assert planner.llm.client_kwargs.get("timeout") == 30.0
    assert planner.rewriter_llm.client_kwargs.get("timeout") == 30.0
    assert executor.llm.client_kwargs.get("timeout") == 30.0
    assert analyzer.llm.client_kwargs.get("timeout") == 30.0

    # Analyzer timeout falls back deterministically without fabricating
    with patch("langchain_ollama.ChatOllama.invoke", side_effect=TimeoutError("Ollama timed out")):
        out = analyzer.run({
            "question": "Summarize orders",
            "results": [{"order_id": 1, "amount": 100.0}],
            "columns": ["order_id", "amount"],
            "plan": {"intent": "exploratory_query"},
            "limitations": [],
            "ambiguity_warnings": [],
        })
    assert "1 matching record" in out["answer"].lower()
