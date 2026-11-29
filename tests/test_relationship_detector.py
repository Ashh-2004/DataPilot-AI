"""Unit tests for the multi-table relationship detector."""

import duckdb
import pandas as pd
import pytest
import time

from app.services.relationship_detector import (
    are_types_compatible,
    calculate_name_similarity,
    detect_relationships,
    get_relationships,
    update_relationship_status,
    save_relationship,
    delete_relationship,
)


@pytest.fixture
def multi_table_db(tmp_path):
    db_path = str(tmp_path / "test_relations.duckdb")

    customers = pd.DataFrame({
        "customer_id": [f"CUST_{i:03d}" for i in range(1, 11)],
        "name": [f"Customer {i}" for i in range(1, 11)],
    })

    products = pd.DataFrame({
        "product_id": [f"PROD_{i:03d}" for i in range(1, 6)],
        "price": [10.0 * i for i in range(1, 6)],
    })

    # Orders has 100% overlap with customers and products
    orders = pd.DataFrame({
        "order_id": [f"ORD_{i:03d}" for i in range(1, 21)],
        "customer_id": [f"CUST_{(i % 10) + 1:03d}" for i in range(20)],
        "product_id": [f"PROD_{(i % 5) + 1:03d}" for i in range(20)],
        "amount": [50.0 + i for i in range(20)],
    })

    # Unrelated table with low overlap (<90%)
    other_table = pd.DataFrame({
        "customer_id": [f"CUST_{i:03d}" for i in range(50, 60)],  # completely disjoint
        "info": ["x"] * 10,
    })

    with duckdb.connect(db_path) as conn:
        conn.register("df_customers", customers)
        conn.execute('CREATE TABLE "customers" AS SELECT * FROM df_customers')
        conn.register("df_products", products)
        conn.execute('CREATE TABLE "products" AS SELECT * FROM df_products')
        conn.register("df_orders", orders)
        conn.execute('CREATE TABLE "orders" AS SELECT * FROM df_orders')
        conn.register("df_other", other_table)
        conn.execute('CREATE TABLE "other" AS SELECT * FROM df_other')

    return db_path


def test_type_compatibility():
    assert are_types_compatible("INTEGER", "BIGINT")
    assert are_types_compatible("VARCHAR", "TEXT")
    assert are_types_compatible("DECIMAL(10,2)", "DOUBLE")
    assert are_types_compatible("INTEGER", "DOUBLE")
    assert not are_types_compatible("VARCHAR", "INTEGER")
    assert not are_types_compatible("TIMESTAMP", "INTEGER")


def test_name_similarity():
    assert calculate_name_similarity("customer_id", "customer_id", "orders", "customers") == 1.0
    assert calculate_name_similarity("CustomerID", "customer_id", "orders", "customers") == 1.0
    assert calculate_name_similarity("customer_id", "id", "orders", "customers") >= 0.95
    assert calculate_name_similarity("order_id", "id", "payments", "orders") >= 0.95
    assert calculate_name_similarity("amount", "customer_id", "orders", "customers") < 0.5


def test_detect_relationships_overlap_threshold(multi_table_db):
    rels = detect_relationships(multi_table_db)

    # Should detect orders.customer_id -> customers.customer_id
    cust_rel = next((r for r in rels if r["from_table"] == "orders" and r["to_table"] == "customers"), None)
    assert cust_rel is not None
    assert cust_rel["from_column"] == "customer_id"
    assert cust_rel["to_column"] == "customer_id"
    assert cust_rel["overlap_ratio"] == 1.0
    assert cust_rel["confidence"] >= 0.85
    assert cust_rel["cardinality"] == "many-to-one"

    # Should detect orders.product_id -> products.product_id
    prod_rel = next((r for r in rels if r["from_table"] == "orders" and r["to_table"] == "products"), None)
    assert prod_rel is not None
    assert prod_rel["from_column"] == "product_id"
    assert prod_rel["to_column"] == "product_id"
    assert prod_rel["overlap_ratio"] == 1.0
    assert prod_rel["confidence"] >= 0.85

    # Should NOT detect relationship from other -> customers (overlap is 0%)
    other_rel = next((r for r in rels if r["from_table"] == "other" and r["to_table"] == "customers"), None)
    assert other_rel is None


def test_get_and_update_relationships(multi_table_db):
    detect_relationships(multi_table_db)

    confirmed = get_relationships(multi_table_db, status="confirmed")
    assert len(confirmed) >= 2

    all_rels = get_relationships(multi_table_db)
    rel_id = all_rels[0]["id"]

    # Reject relationship
    update_relationship_status(multi_table_db, rel_id, "rejected")
    after_reject = get_relationships(multi_table_db, status="confirmed")
    assert not any(r["id"] == rel_id for r in after_reject)

    # Confirm relationship again
    update_relationship_status(multi_table_db, rel_id, "confirmed")
    after_confirm = get_relationships(multi_table_db, status="confirmed")
    assert any(r["id"] == rel_id for r in after_confirm)


def test_save_and_delete_custom_relationship(multi_table_db):
    custom_rel = {
        "id": "orders.custom_key->customers.custom_key",
        "from_table": "orders",
        "from_column": "custom_key",
        "to_table": "customers",
        "to_column": "custom_key",
        "confidence": 1.0,
        "overlap_ratio": 1.0,
        "cardinality": "many-to-one",
        "status": "confirmed",
    }
    save_relationship(multi_table_db, custom_rel)

    rels = get_relationships(multi_table_db)
    assert any(r["id"] == "orders.custom_key->customers.custom_key" for r in rels)

    delete_relationship(multi_table_db, "orders.custom_key->customers.custom_key")
    rels_after = get_relationships(multi_table_db)
    assert not any(r["id"] == "orders.custom_key->customers.custom_key" for r in rels_after)


def test_relationship_evidence_and_missing_reference_ratio(tmp_path):
    db_path = str(tmp_path / "missing_refs.duckdb")
    parents = pd.DataFrame({"customer_id": ["C1", "C2", "C3"]})
    children = pd.DataFrame({"customer_id": ["C1", "C2", "MISSING", None]})
    with duckdb.connect(db_path) as conn:
        conn.register("parents_df", parents)
        conn.execute('CREATE TABLE "customers" AS SELECT * FROM parents_df')
        conn.register("children_df", children)
        conn.execute('CREATE TABLE "orders" AS SELECT * FROM children_df')

    relationships = detect_relationships(db_path, auto_persist=False)
    assert relationships == []

    children.loc[children["customer_id"] == "MISSING", "customer_id"] = "C3"
    with duckdb.connect(db_path) as conn:
        conn.register("children_df", children)
        conn.execute('CREATE OR REPLACE TABLE "orders" AS SELECT * FROM children_df')
    relationships = detect_relationships(db_path, auto_persist=False)
    relation = next(item for item in relationships if item["from_table"] == "orders")
    assert relation["referential_integrity"] == 100.0
    assert relation["evidence"]["overlapping_distinct_values"] == 3


def test_similar_names_and_incompatible_types_do_not_create_relationships(tmp_path):
    db_path = str(tmp_path / "false_candidates.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute("CREATE TABLE customers (customer_id INTEGER, name VARCHAR)")
        conn.execute("INSERT INTO customers VALUES (1, 'A'), (2, 'B')")
        conn.execute("CREATE TABLE events (customer_id VARCHAR, label VARCHAR)")
        conn.execute("INSERT INTO events VALUES ('unrelated', 'x'), ('other', 'y')")
    assert detect_relationships(db_path, auto_persist=False) == []


def test_two_small_tables_complete_quickly_without_llm(multi_table_db):
    started = time.perf_counter()
    relationships = detect_relationships(multi_table_db, auto_persist=False)
    elapsed = time.perf_counter() - started
    assert relationships
    assert elapsed < 5.0
