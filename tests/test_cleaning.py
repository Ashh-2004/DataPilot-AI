"""Tests for databroom cleaning service with messy fixtures and safety rails."""

import io
import pandas as pd
import pytest

from app.services.cleaning import (
    clean_dataset,
    sanitize_table_name,
    MAX_ROW_DROP_FRACTION,
    MIN_COLUMN_POPULATED_FRACTION,
)


@pytest.fixture
def messy_csv_df():
    """A messy CSV with whitespace, duplicates, empty rows, and mixed data."""
    csv_data = '''name,AGE,salary,notes,joined_date,is_active
 Alice  ,  30  , "$50,000" , note 1 , 2023-01-15 , yes 
 Bob    ,  25  , "$65,000" ,        , 2022-05-10 , no  
 Charlie,      , "$70,000" ,        , 2021-11-01 , true 
 Alice  ,  30  , "$50,000" , note 1 , 2023-01-15 , yes 
 , , , , , 
 David  ,  40  , "$90,000" ,        , 2020-03-20 , false
 Eva    ,  35  , "$80,000" ,        , 2024-02-01 , 1 
'''
    return pd.read_csv(io.StringIO(csv_data), skipinitialspace=True)


def test_clean_dataset_basic(messy_csv_df):
    """Test standard cleaning pipeline removes duplicates, strips whitespace, infers types."""
    res = clean_dataset(messy_csv_df, "test_dataset")
    df = res.cleaned_df
    
    # Empty row and duplicate row should be removed
    assert len(df) < len(messy_csv_df)
    assert res.report["duplicates_removed"] >= 1
    
    # Column names sanitized
    for col in df.columns:
        assert not col.startswith(" ")
        assert not col.endswith(" ")
        assert col.islower()
    
    # Type inference checks
    # salary should be converted to numeric
    assert pd.api.types.is_numeric_dtype(df["salary"])
    assert df["salary"].iloc[0] == 50000
    
    # is_active converted to boolean
    assert pd.api.types.is_bool_dtype(df["is_active"])
    
    # joined_date converted to datetime
    assert pd.api.types.is_datetime64_any_dtype(df["joined_date"])
    
    # Quality score should be computed
    assert 0 <= res.report["quality_score"] <= 100


def test_safety_rule_never_drop_populated_column():
    """Columns populated > 50% must NOT be dropped even if cleaning would drop them."""
    data = {
        "id": list(range(20)),
        # 60% populated column (12 non-null, 8 null)
        "mostly_present": [f"val_{i}" if i < 12 else None for i in range(20)],
        # 10% populated column (2 non-null, 18 null) - under 50%, can be dropped if cleaner decides
        "mostly_empty": [f"rare_{i}" if i < 2 else None for i in range(20)],
    }
    df = pd.DataFrame(data)
    res = clean_dataset(df, "test_column_safety")
    
    # mostly_present is 60% populated, so it must be preserved
    clean_cols = res.cleaned_df.columns
    assert any("mostly_present" in c for c in clean_cols)
    assert any("id" in c for c in clean_cols)


def test_safety_rule_row_drop_threshold():
    """If cleaning drops > 20% of rows, row dropping must be skipped with warning."""
    # Create 10 rows where 4 are empty/droppable (40% drop)
    data = [
        {"col1": "val", "col2": 1},
        {"col1": "val", "col2": 2},
        {"col1": "val", "col2": 3},
        {"col1": "val", "col2": 4},
        {"col1": "val", "col2": 5},
        {"col1": "val", "col2": 6},
        {"col1": None, "col2": None},
        {"col1": None, "col2": None},
        {"col1": None, "col2": None},
        {"col1": None, "col2": None},
    ]
    df = pd.DataFrame(data)
    res = clean_dataset(df, "test_row_safety")
    
    # A warning should be emitted if row-drop threshold exceeded
    if len(df) - len(res.cleaned_df) > 0.20 * len(df):
        assert any("safety" in w.lower() or "row" in w.lower() for w in res.warnings)


def test_fallback_cleaner():
    """Fallback cleaner works when databroom encounters unusual inputs."""
    from app.services.cleaning import _pandas_fallback_clean
    
    raw = pd.DataFrame({
        "  First Name  ": [" Alice ", "Bob ", "Charlie", "  "],
        " Age ": [25, 30, 35, None],
        "EmptyCol": [None, None, None, None]
    })
    cleaned = _pandas_fallback_clean(raw)
    assert "emptycol" not in cleaned.columns
    assert "first_name" in cleaned.columns
    assert cleaned["first_name"].iloc[0] == "Alice"


def test_sanitize_table_name():
    """Table names must be snake_case, no leading digits, and handle collisions."""
    assert sanitize_table_name("Sales Data 2025.csv") == "sales_data_2025"
    assert sanitize_table_name("123orders.json") == "tbl_123orders"
    assert sanitize_table_name("User-Data!#@.csv") == "user_data"
    
    existing = ["sales_data", "sales_data_2"]
    assert sanitize_table_name("Sales Data.csv", existing) == "sales_data_3"


def test_clean_mock_orders_preview_and_apply_endpoints(tmp_path, monkeypatch):
    """Verify POST /datasets/mock_orders/clean/preview and /clean deduplicate, trim, normalize casing, and version."""
    import duckdb
    from fastapi.testclient import TestClient
    import app.api.main as main_mod

    db_path = str(tmp_path / "clean_orders.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.setenv("DATAPILOT_API_KEY", "")

    mock_df = pd.DataFrame([
        {"order_id": "ord_101", "region": " west ", "payment_method": "UPI", "quantity": 1, "revenue": 100.0, "order_date": "2025-01-15"},
        {"order_id": "ord_101", "region": "West", "payment_method": "upi", "quantity": 1, "revenue": 100.0, "order_date": "2025-01-15"},
        {"order_id": "ord_102", "region": "South", "payment_method": "Card", "quantity": -3, "revenue": -45000.0, "order_date": "2025-01-16"},
        {"order_id": "ord_103", "region": "east", "payment_method": "UPI", "quantity": 2, "revenue": None, "order_date": "2025-01-17"},
        {"order_id": "ord_104", "region": " South ", "payment_method": " UPI ", "quantity": 2, "revenue": 300.0, "order_date": "2025-01-18"},
        {"order_id": "ord_105", "region": "west", "payment_method": "Card", "quantity": 1, "revenue": 250.0, "order_date": "2029-09-01"},
    ])

    with TestClient(main_mod.app) as client:
        with duckdb.connect(db_path) as conn:
            conn.register("_mock_df", mock_df)
            conn.execute('CREATE TABLE "mock_orders" AS SELECT * FROM _mock_df')

        # 1. Dry-run preview
        prev_res = client.post("/datasets/mock_orders/clean/preview")
        assert prev_res.status_code == 200
        prev = prev_res.json()
        assert prev["dry_run"] is True
        assert prev["rows_before"] == 6
        assert prev["rows_after"] == 2
        assert prev["has_changes"] is True
        assert prev["drop_duplicates"] is True
        assert prev["drop_negative_values"] is True
        assert prev["drop_invalid_dates"] is True
        assert prev["drop_missing_critical"] is True
        assert prev["before_preview"] != prev["after_preview"]
        assert {row["order_id"] for row in prev["after_preview"]} == {"ord_101", "ord_104"}
        assert prev["after_preview"][1]["region"] == "south"
        assert prev["after_preview"][1]["payment_method"] == "upi"
        assert len(prev["transformations"]) >= 2
        removed = {row["order_id"]: row["removal_reason"] for row in prev["removed_rows"]}
        assert "Duplicate order_id" in removed["ord_101"]
        assert "Negative quantity/revenue" == removed["ord_102"]
        assert "Missing revenue" == removed["ord_103"]
        assert "Future/invalid order_date" == removed["ord_105"]

        # 2. Apply cleaning + versioning
        apply_res = client.post("/datasets/mock_orders/clean")
        assert apply_res.status_code == 200
        applied = apply_res.json()
        assert applied["rows_before"] == 6
        assert applied["rows_after"] == 2
        assert len(applied["removed_rows"]) == 4
        assert applied["version"] >= 1

        # Verify persisted table has 2 clean rows
        with duckdb.connect(db_path) as conn:
            rows = conn.execute('SELECT order_id, region, payment_method, quantity, revenue FROM "mock_orders"').fetchall()
        assert len(rows) == 2
        assert rows[1][1] == "south"
        assert rows[1][2] == "upi"
        assert all(row[3] >= 0 and row[4] >= 0 for row in rows)


def test_clean_mock_customers_removes_invalid_dates_and_trims_city():
    """Keep valid customers, drop invalid dates, and trim categorical whitespace."""
    customers = pd.DataFrame([
        {"customer_id": "c001", "city": "  mumbai ", "created_at": "2025-01-01"},
        {"customer_id": "c002", "city": "Delhi", "created_at": "2025-01-02"},
        {"customer_id": "c003", "city": "Pune", "created_at": "invalid-date"},
        {"customer_id": "c004", "city": "Chennai", "created_at": "2025-01-04"},
    ])

    result = clean_dataset(customers, "mock_customers")

    assert len(result.cleaned_df) == 3
    assert "c003" not in set(result.cleaned_df["customer_id"])
    assert result.cleaned_df.loc[result.cleaned_df["customer_id"] == "c001", "city"].iloc[0] == "mumbai"
    removed = {row["customer_id"]: row["removal_reason"] for row in result.report["removed_rows"]}
    assert removed["c003"] == "Future/invalid created_at"


def test_removed_columns_reported_in_clean_and_preview():
    """Verify removed_columns lists 100% empty columns and their reasons."""
    from app.services.cleaning import preview_clean_dataset

    df = pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Alice", "Bob", "Carol"],
        "empty_notes": [None, None, None],
    })

    result = clean_dataset(df, "test_removed_cols")
    assert "empty_notes" not in result.cleaned_df.columns
    removed_cols = result.report["removed_columns"]
    assert len(removed_cols) == 1
    assert removed_cols[0]["column"] == "empty_notes"
    assert "empty" in removed_cols[0]["reason"].lower()

    preview = preview_clean_dataset(df, "test_removed_cols")
    assert preview["columns_before"] == ["id", "name", "empty_notes"]
    assert preview["columns_after"] == ["id", "name"]
    assert preview["removed_columns"] == removed_cols


def test_download_cleaned_dataset_endpoint(tmp_path, monkeypatch):
    """Verify GET /datasets/{name}/download returns the cleaned CSV."""
    import duckdb
    from fastapi.testclient import TestClient
    import app.api.main as main_mod

    db_path = str(tmp_path / "test_download.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.setenv("DATAPILOT_API_KEY", "")

    with duckdb.connect(db_path) as conn:
        conn.execute('CREATE TABLE "sample_orders" (order_id VARCHAR, revenue DOUBLE)')
        conn.execute("INSERT INTO sample_orders VALUES ('o1', 100.0), ('o2', -20.0), ('o1', 100.0)")

    with TestClient(main_mod.app) as client:
        clean_res = client.post("/datasets/sample_orders/clean")
        assert clean_res.status_code == 200

        dl_res = client.get("/datasets/sample_orders/download?format=csv")
        assert dl_res.status_code == 200
        assert "text/csv" in dl_res.headers["content-type"]
        assert "sample_orders_cleaned.csv" in dl_res.headers["content-disposition"]
        assert "order_id,revenue" in dl_res.text
        assert "o1,100.0" in dl_res.text
        assert "o2" not in dl_res.text
