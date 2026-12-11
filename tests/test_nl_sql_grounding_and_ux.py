"""Tests for conversational routing, visualization advice, grounded NL-to-SQL, and UX fixes."""

from __future__ import annotations

import duckdb
import pandas as pd

from app.agents.analyzer import AnalyzerAgent
from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool
from app.mcp.neo4j_tool import Neo4jTool
from app.ml.anomaly_detector import AnomalyDetector


def _setup_two_table_db(tmp_path) -> DuckDBTool:
    db_path = str(tmp_path / "test_grounding.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE zip_codes (zip_code INTEGER, count INTEGER);"
            "INSERT INTO zip_codes VALUES (90003, 1), (90103, 1), (90403, 1);"
        )
        conn.execute(
            "CREATE TABLE my_file_1 (rank INTEGER, artist VARCHAR, tour_title VARCHAR, "
            "actual_gross BIGINT, average_gross BIGINT, shows INTEGER, year_s VARCHAR);"
            "INSERT INTO my_file_1 VALUES "
            "(1, 'Beyonce', 'Renaissance World Tour', 579800000, 10353571, 56, '2023'),"
            "(2, 'Taylor Swift', 'The Eras Tour', 1039263762, 17321063, 60, '2023-2024');"
        )
    return DuckDBTool(db_path)


def test_conversational_greeting_skips_sql_and_uses_selected_table(tmp_path) -> None:
    tool = _setup_two_table_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    plan_out = planner.run({"question": "Hi", "table_name": "my_file_1"})
    assert plan_out["plan"]["intent"] == "conversational"
    assert plan_out["plan"]["tables"] == ["my_file_1"]

    exec_out = executor.run(plan_out)
    assert exec_out["final_sql"] is None
    assert "my_file_1" in exec_out["answer"]

    final_out = analyzer.run({**plan_out, **exec_out})
    assert final_out["anomaly"] is False
    assert final_out["chart"] is None
    assert "my_file_1" in final_out["answer"]


def test_visualization_advice_lists_active_table_attributes(tmp_path) -> None:
    tool = _setup_two_table_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    plan_out = planner.run({
        "question": "What types of attributes can be visualized here",
        "table_name": "my_file_1",
    })
    assert plan_out["plan"]["intent"] == "visualization_advice"
    assert plan_out["plan"]["tables"] == ["my_file_1"]

    exec_out = executor.run(plan_out)
    assert exec_out["final_sql"] is None
    assert "actual_gross" in exec_out["answer"]
    assert "artist" in exec_out["answer"]
    assert "zip_code" not in exec_out["answer"]

    final_out = analyzer.run({**plan_out, **exec_out})
    assert final_out["anomaly"] is False
    assert final_out["chart"] is None


def test_parse_llm_sql_plan_salvages_malformed_json_and_fences() -> None:
    raw_output = 'Sure! Here is the SQL:\n```sql\nSELECT "artist", SUM("actual_gross") AS total FROM "my_file_1" GROUP BY "artist" ORDER BY total DESC LIMIT 10;\n```'
    parsed = PlannerAgent._parse_llm_sql_plan(raw_output, ["my_file_1"])
    assert parsed["sql_hint"].startswith('SELECT "artist"')
    assert parsed["tables"] == ["my_file_1"]


def test_validate_and_repair_plan_fuzzy_repairs_column(tmp_path) -> None:
    tool = _setup_two_table_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    all_cols = tool.get_all_column_names()
    repaired = planner._validate_and_repair_plan(
        {"intent": "top_artists", "tables": ["my_file_1"], "sql_hint": 'SELECT "artist", SUM("actual_gros") AS total FROM "my_file_1" GROUP BY "artist"'},
        ["my_file_1"],
        all_cols,
    )
    assert '"actual_gross"' in repaired["sql_hint"]


def test_average_gross_not_misclassified_as_demographics() -> None:
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")
    overview = {
        "tables": [
            {
                "name": "my_file_1",
                "row_count": 20,
                "columns": [
                    {"name": "rank", "type": "INTEGER"},
                    {"name": "artist", "type": "VARCHAR"},
                    {"name": "actual_gross", "type": "BIGINT"},
                    {"name": "average_gross", "type": "BIGINT"},
                    {"name": "shows", "type": "INTEGER"},
                    {"name": "year_s", "type": "VARCHAR"},
                ],
                "sample": [],
            }
        ]
    }
    res = analyzer._overview_fallback(overview)
    ans = res["answer"]
    # average_gross should be under Numeric & KPI Metrics, not Demographics & Identification
    for line in ans.splitlines():
        if "Demographics & Identification" in line:
            assert "average_gross" not in line
        if "Numeric & KPI Metrics" in line:
            assert "average_gross" in line


def test_anomaly_detector_skips_zip_code_when_metric_exists() -> None:
    detector = AnomalyDetector()
    df = pd.DataFrame({
        "zip_code": [90003, 90004, 90005, 90006, 90007, 90008, 90009, 90010, 90011, 90403],
        "count": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    })
    res = detector.detect(df)
    assert res["has_anomaly"] is False


def test_dataset_overview_scopes_to_selected_table(tmp_path) -> None:
    tool = _setup_two_table_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    plan_out = planner.run({
        "question": "Give me a complete overview of this dataset: row count, column types, key entities, and what each column represents.",
        "table_name": "my_file_1",
    })
    assert plan_out["plan"]["intent"] == "dataset_overview"
    assert plan_out["plan"]["tables"] == ["my_file_1"]

    overview_tables = [t["name"] for t in plan_out["dataset_overview"]["tables"]]
    assert overview_tables == ["my_file_1"]

    fallback_out = analyzer._overview_fallback(plan_out["dataset_overview"])
    assert "my_file_1" in fallback_out["answer"]
    assert "zip_codes" not in fallback_out["answer"]


def test_descriptive_stats_question_summarizes_all_numeric_metrics(tmp_path) -> None:
    tool = _setup_two_table_db(tmp_path)
    planner = PlannerAgent(duckdb_tool=tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(duckdb_tool=tool, neo4j_tool=None)
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")

    plan_out = planner.run({
        "question": "Summarize the key numeric metrics (count, mean, median, min, max, standard deviation) and describe their distributions or skewness.",
        "table_name": "my_file_1",
    })
    assert plan_out["plan"]["intent"] == "descriptive_stats"
    assert plan_out["plan"]["tables"] == ["my_file_1"]

    exec_out = executor.run(plan_out)
    assert exec_out.get("error") is None
    metrics = {r["metric"] for r in exec_out["results"]}
    assert "actual_gross" in metrics
    assert "average_gross" in metrics
    assert "shows" in metrics

    final_out = analyzer.run({**plan_out, **exec_out})
    assert "Numeric Metrics Summary for `my_file_1`" in final_out["answer"]
    assert "actual_gross" in final_out["answer"]
    assert "skewness" in final_out["answer"].lower() or "symmetric" in final_out["answer"].lower() or "skewed" in final_out["answer"].lower()


