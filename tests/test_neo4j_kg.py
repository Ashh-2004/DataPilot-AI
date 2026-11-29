"""Unit tests for Neo4j knowledge graph builder and pipeline integration."""

from unittest.mock import MagicMock
import pandas as pd
import pytest

from app.analysis.pipeline import AutoAnalysisPipeline
from app.mcp.neo4j_tool import Neo4jTool


@pytest.fixture
def sample_kg_df():
    return pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104, 105, 106],
            "customer_name": ["Alice", "Bob", "Charlie", "David", "Eve", "Frank"],
            "product_code": ["P1", "P2", "P3", "P1", "P2", "P3"],
            "region": ["North", "South", "East", "West", "North", "South"],
            "department": ["Sales", "Engineering", "Sales", "Support", "Support", "Engineering"],
            "order_key": ["O1", "O2", "O3", "O4", "O5", "O6"],
            "employee_id": ["E1", "E2", "E3", "E4", "E5", "E6"],
            "category": ["A", "B", "A", "B", "C", "A"],
            "amount": [100.5, 200.0, 150.75, 300.2, 50.0, 75.25],
            "created_at": pd.date_range("2024-01-01", periods=6).astype(str),
        }
    )


def test_build_knowledge_graph_scans_entities_and_builds_graph(sample_kg_df):
    tool = Neo4jTool("bolt://localhost:7687", "neo4j", "test")
    tool.driver = MagicMock()
    mock_session = MagicMock()
    tool.driver.session.return_value.__enter__.return_value = mock_session

    res = tool.build_knowledge_graph(sample_kg_df, "sales_table")

    # Verify return structure
    assert isinstance(res, dict)
    assert "nodes_created" in res
    assert "relationships_created" in res
    assert "entities" in res

    # Entities should include customer_id, customer_name, product_code, region, department, order_key, employee_id, category
    # but NOT amount or created_at
    expected_entities = [
        "customer_id",
        "customer_name",
        "product_code",
        "region",
        "department",
        "order_key",
        "employee_id",
        "category",
    ]
    assert res["entities"] == expected_entities
    assert "amount" not in res["entities"]
    assert "created_at" not in res["entities"]

    # Verify session.run calls were made
    assert mock_session.run.called
    calls = [c.args[0] for c in mock_session.run.call_args_list]

    # Verify MERGE is used, not CREATE
    for query in calls:
        assert "MERGE" in query
        assert "CREATE " not in query

    # Check Table node query
    assert any("MERGE (t:Table {name: $table_name})" in q for q in calls)

    # Check Entity node and HAS_ENTITY relationship
    assert any("MERGE (e:Entity {name: $col_name})" in q and "MERGE (t)-[:HAS_ENTITY]->(e)" in q for q in calls)

    # Check RELATED_TO relationship for shared root (customer_id and customer_name)
    assert any("MERGE (e1)-[:RELATED_TO]->(e2)" in q for q in calls)

    # nodes: 1 table + 8 entities = 9
    assert res["nodes_created"] == 9
    # relationships: 8 HAS_ENTITY + 1 RELATED_TO (customer_id, customer_name) = 9
    assert res["relationships_created"] == 9


def test_pipeline_includes_knowledge_graph(tmp_path):
    duckdb_file = str(tmp_path / "test.duckdb")
    mock_neo4j = MagicMock()
    mock_neo4j.build_knowledge_graph.return_value = {
        "nodes_created": 3,
        "relationships_created": 3,
        "entities": ["customer_id", "customer_name"],
    }

    pipeline = AutoAnalysisPipeline(duckdb_path=duckdb_file, neo4j_tool=mock_neo4j)
    df = pd.DataFrame(
        {
            "customer_id": [f"C_{i}" for i in range(20)],
            "customer_name": [f"Name_{i}" for i in range(20)],
            "revenue": [10.0 * i for i in range(20)],
        }
    )

    report = pipeline.run(df, table_name="test_pipeline_kg")

    # Verify knowledge_graph is returned in report as attribute, dict-key, and to_dict()
    assert hasattr(report, "knowledge_graph")
    assert report.knowledge_graph["entities"] == ["customer_id", "customer_name"]
    assert report["knowledge_graph"]["nodes_created"] == 3
    assert report.to_dict()["knowledge_graph"]["relationships_created"] == 3
    assert mock_neo4j.build_knowledge_graph.called

