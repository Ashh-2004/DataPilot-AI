"""Targeted tests for dataset deletion endpoint and DuckDB/Neo4j cleanup."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.main import app
from app.mcp.duckdb_tool import DuckDBTool


class _FakeNeo4j:
    def __init__(self) -> None:
        self.deleted_tables: list[str] = []

    def delete_table_graph(self, table_name: str) -> None:
        self.deleted_tables.append(table_name)


class _FakeEventBus:
    def __init__(self) -> None:
        self.events: list[object] = []

    def publish(self, event: object) -> None:
        self.events.append(event)


def _setup_test_app(tmp_path: Path):
    db_path = str(tmp_path / "test_delete.duckdb")
    tool = DuckDBTool(db_path)
    neo4j = _FakeNeo4j()
    bus = _FakeEventBus()

    with tool._connect() as conn:
        conn.execute('CREATE TABLE "sample_sales" (id INTEGER, amount DOUBLE)')
        conn.execute('INSERT INTO "sample_sales" VALUES (1, 100.0), (2, 200.0)')
        conn.execute('CREATE TABLE "sample_sales__raw" (id INTEGER, amount DOUBLE)')
        conn.execute('CREATE TABLE "sample_sales__v1" (id INTEGER, amount DOUBLE)')
        conn.execute('CREATE TABLE "other_table" (id INTEGER)')
        conn.execute(
            "INSERT INTO _cleaning_reports (table_name, report) VALUES ('sample_sales', '{}')"
        )
        conn.execute(
            "INSERT INTO _column_mappings (table_name, mapping) VALUES ('sample_sales', '{}')"
        )
        conn.execute(
            "INSERT INTO _dataset_reports (table_name, version, report) VALUES ('sample_sales', 1, '{}')"
        )
        conn.execute(
            "INSERT INTO _table_relationships (id, from_table, from_column, to_table, to_column, confidence, overlap_ratio, cardinality, status) "
            "VALUES ('sample_sales.id->other_table.id', 'sample_sales', 'id', 'other_table', 'id', 1.0, 1.0, 'many-to-one', 'confirmed')"
        )

    app.state.datapilot = SimpleNamespace(
        duckdb_tool=tool,
        neo4j_tool=neo4j,
        event_bus=bus,
    )
    return tool, neo4j, bus


def test_delete_dataset_removes_tables_metadata_and_graph(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)
    tool, neo4j, bus = _setup_test_app(tmp_path)

    client = TestClient(app)
    resp = client.delete("/datasets/sample_sales")
    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] is True
    assert body["table_name"] == "sample_sales"
    assert set(body["dropped_tables"]) == {
        "sample_sales",
        "sample_sales__raw",
        "sample_sales__v1",
    }

    with tool._connect() as conn:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert "sample_sales" not in tables
        assert "sample_sales__raw" not in tables
        assert "sample_sales__v1" not in tables
        assert "other_table" in tables

        assert conn.execute(
            "SELECT COUNT(*) FROM _cleaning_reports WHERE table_name = 'sample_sales'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM _column_mappings WHERE table_name = 'sample_sales'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM _dataset_reports WHERE table_name = 'sample_sales'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM _table_relationships WHERE from_table = 'sample_sales' OR to_table = 'sample_sales'"
        ).fetchone()[0] == 0

    assert neo4j.deleted_tables == ["sample_sales"]
    assert len(bus.events) == 1


def test_delete_dataset_not_found_and_invalid_name(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)
    _setup_test_app(tmp_path)

    client = TestClient(app)
    assert client.delete("/datasets/nonexistent_tbl").status_code == 404
    assert client.delete("/datasets/_cleaning_reports").status_code == 400


def test_delete_dataset_requires_admin_auth_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_KEY", "user-secret")
    monkeypatch.setenv("DATAPILOT_ADMIN_KEY", "admin-secret")
    _setup_test_app(tmp_path)

    client = TestClient(app)
    assert client.delete("/datasets/sample_sales").status_code == 401
    assert (
        client.delete(
            "/datasets/sample_sales", headers={"X-API-Key": "user-secret"}
        ).status_code
        == 403
    )
    ok = client.delete(
        "/datasets/sample_sales", headers={"X-API-Key": "admin-secret"}
    )
    assert ok.status_code == 200
