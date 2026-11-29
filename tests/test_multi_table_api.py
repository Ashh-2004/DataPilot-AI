"""Unit and integration tests for multi-table upload, relationships API, and join guardrails."""

import io
import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.services.sql_guardrails import (
    SQLValidationError,
    check_join_row_explosion,
    validate_sql,
)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        test_client.post("/reset")
        yield test_client
        test_client.post("/reset")


def test_sql_guardrails_join_missing_keys():
    # JOIN without ON or USING condition should fail
    bad_join_sql = "SELECT * FROM orders JOIN customers"
    with pytest.raises(SQLValidationError, match="Missing join keys"):
        validate_sql(bad_join_sql)

    # Valid JOIN with ON condition should pass
    good_join_sql = 'SELECT * FROM "orders" JOIN "customers" ON "orders"."customer_id" = "customers"."customer_id"'
    val = validate_sql(good_join_sql)
    assert "JOIN" in val
    assert "LIMIT" in val


def test_sql_guardrails_ambiguous_columns():
    table_cols = {
        "orders": ["order_id", "customer_id", "total_amount"],
        "customers": ["customer_id", "customer_name", "city"],
    }
    # Unqualified customer_id is in both orders and customers
    ambiguous_sql = 'SELECT customer_id, total_amount FROM "orders" JOIN "customers" ON "orders"."customer_id" = "customers"."customer_id"'
    with pytest.raises(SQLValidationError, match="Ambiguous column reference"):
        validate_sql(ambiguous_sql, table_columns=table_cols)

    # Properly qualified columns should pass
    qualified_sql = 'SELECT "orders"."customer_id", "orders"."total_amount" FROM "orders" JOIN "customers" ON "orders"."customer_id" = "customers"."customer_id"'
    val = validate_sql(qualified_sql, table_columns=table_cols)
    assert "LIMIT" in val


def test_join_row_explosion_warning():
    table_counts = {"orders": 100, "customers": 50}
    # Result count reasonable
    assert check_join_row_explosion(95, table_counts) is None

    # Result count much larger than largest input table (100)
    explosion_msg = check_join_row_explosion(2500, table_counts)
    assert explosion_msg is not None
    assert "Row explosion warning" in explosion_msg


def test_multi_file_upload_and_relationship_detection(client):
    customers_csv = "customer_id,name,city\nCUST_001,Alice,NYC\nCUST_002,Bob,LA\nCUST_003,Charlie,SF\n"
    orders_csv = "order_id,customer_id,amount\nORD_001,CUST_001,100\nORD_002,CUST_002,150\nORD_003,CUST_001,200\n"

    files = [
        ("files", ("customers.csv", io.BytesIO(customers_csv.encode("utf-8")), "text/csv")),
        ("files", ("orders.csv", io.BytesIO(orders_csv.encode("utf-8")), "text/csv")),
    ]

    res = client.post("/upload", files=files)
    assert res.status_code == 202
    job = res.json()
    assert job["job_id"]
    status = client.get(job["status_url"]).json()
    assert status["status"] == "completed"
    data = client.get(job["result_url"]).json()
    assert "tables" in data
    assert "customers" in data["tables"]
    assert "orders" in data["tables"]

    # Dataset summaries must reflect API uploads immediately, even after an earlier empty lookup.
    datasets = client.get("/datasets").json()
    assert {d["table_name"] for d in datasets} >= {"customers", "orders"}

    # Check relationships detected
    rels_res = client.get("/relationships")
    assert rels_res.status_code == 200
    rels = rels_res.json()
    assert len(rels) >= 1
    cust_rel = next((r for r in rels if r["from_table"] == "orders" and r["to_table"] == "customers"), None)
    assert cust_rel is not None
    assert cust_rel["from_column"] == "customer_id"
    assert cust_rel["to_column"] == "customer_id"
    assert cust_rel["status"] == "confirmed"

    # Confirm relationship endpoint
    rel_id = cust_rel["id"]
    client.post(f"/relationships/{rel_id}/reject")
    after_reject = client.get("/relationships?status=confirmed").json()
    assert not any(r["id"] == rel_id for r in after_reject)

    client.post(f"/relationships/{rel_id}/confirm")
    after_confirm = client.get("/relationships?status=confirmed").json()
    assert any(r["id"] == rel_id for r in after_confirm)
