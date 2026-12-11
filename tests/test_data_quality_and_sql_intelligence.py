"""Targeted tests for DataPilot AI Data Quality & SQL Intelligence improvements."""

from __future__ import annotations

import pandas as pd
import pytest
from unittest.mock import MagicMock

from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.mcp.duckdb_tool import DuckDBTool
from app.services.cleaning import clean_dataset
from app.services.schema_profile import classify_column_role
from app.services.sql_guardrails import SQLValidationError, attempt_safe_sql_correction, validate_sql


# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cafe_style_dirty_df() -> pd.DataFrame:
    """Arbitrary sales dataset exercising all dirty-data edge cases (non-hardcoded)."""
    return pd.DataFrame([
        # Clean row
        {
            "Transaction ID": "TXN_1001",
            "Item": "Coffee",
            "Quantity": "2",
            "Price Per Unit": "3.0",
            "Total Spent": "6.0",
            "Payment Method": "Credit Card",
            "Location": "In-Store",
            "Transaction Date": "2023-01-15",
        },
        # Missing categoricals (Item=UNKNOWN, Payment Method=None, Location=ERROR) -> should NOT be deleted
        {
            "Transaction ID": "TXN_1002",
            "Item": "UNKNOWN",
            "Quantity": "3",
            "Price Per Unit": "2.0",
            "Total Spent": "6.0",
            "Payment Method": None,
            "Location": "ERROR",
            "Transaction Date": "2023-01-16",
        },
        # Missing Total Spent, recoverable via Quantity * Price Per Unit = 4 * 2.5 = 10.0
        {
            "Transaction ID": "TXN_1003",
            "Item": "  tea ",
            "Quantity": "4",
            "Price Per Unit": "2.5",
            "Total Spent": "N/A",
            "Payment Method": "cash",
            "Location": "Takeaway",
            "Transaction Date": "2023-02-01",
        },
        # Missing Price Per Unit, recoverable via Total Spent / Quantity = 12.0 / 3 = 4.0
        {
            "Transaction ID": "TXN_1004",
            "Item": "CAKE",
            "Quantity": "3",
            "Price Per Unit": "UNKNOWN",
            "Total Spent": "12.0",
            "Payment Method": "Digital Wallet",
            "Location": "in-store",
            "Transaction Date": "2023-02-10",
        },
        # Duplicate Transaction ID (TXN_1001)
        {
            "Transaction ID": "TXN_1001",
            "Item": "Coffee",
            "Quantity": "2",
            "Price Per Unit": "3.0",
            "Total Spent": "6.0",
            "Payment Method": "Credit Card",
            "Location": "In-Store",
            "Transaction Date": "2023-01-15",
        },
        # Invalid date
        {
            "Transaction ID": "TXN_1005",
            "Item": "Sandwich",
            "Quantity": "1",
            "Price Per Unit": "5.0",
            "Total Spent": "5.0",
            "Payment Method": "Cash",
            "Location": "Takeaway",
            "Transaction Date": "ERROR",
        },
        # Negative quantity
        {
            "Transaction ID": "TXN_1006",
            "Item": "Juice",
            "Quantity": "-2",
            "Price Per Unit": "3.0",
            "Total Spent": "6.0",
            "Payment Method": "Cash",
            "Location": "In-Store",
            "Transaction Date": "2023-03-01",
        },
        # Math inconsistency (2 * 3.0 != 99.0)
        {
            "Transaction ID": "TXN_1007",
            "Item": "coffee",
            "Quantity": "2",
            "Price Per Unit": "3.0",
            "Total Spent": "99.0",
            "Payment Method": "Credit Card",
            "Location": "Takeaway",
            "Transaction Date": "2023-03-05",
        },
    ])


@pytest.fixture
def cafe_duckdb_tool(tmp_path, cafe_style_dirty_df: pd.DataFrame) -> DuckDBTool:
    """Create a DuckDBTool with a cleaned sales table and preserved __raw table."""
    csv_path = tmp_path / "cafe_sales.csv"
    cafe_style_dirty_df.to_csv(csv_path, index=False)
    db_path = str(tmp_path / "test_cafe.duckdb")
    tool = DuckDBTool(db_path)
    tool.load_file(str(csv_path), "cafe_sales")
    return tool


# ---------------------------------------------------------------------------
# Objective 1 & 4 (7, 8, 9, 10, 12): Cleaning Engine Tests
# ---------------------------------------------------------------------------

def test_missing_categorical_values_preserved_or_filled_unknown(cafe_style_dirty_df: pd.DataFrame):
    """7. Missing categorical values are retained as NULL by default and can be replaced with 'Unknown'."""
    raw_copy = cafe_style_dirty_df.copy(deep=True)

    # Default: keep_null (TXN_1002 has missing Item, Payment Method, Location, but valid Quantity/Price/Total/Date)
    res_null = clean_dataset(cafe_style_dirty_df, "cafe_sales")
    df_null = res_null.cleaned_df
    tx_ids = {str(v).upper() for v in df_null["transaction_id"]}
    assert "TXN_1002" in tx_ids
    row_1002 = df_null.loc[df_null["transaction_id"].astype(str).str.upper() == "TXN_1002"].iloc[0]
    assert pd.isna(row_1002["item"])
    assert pd.isna(row_1002["payment_method"])
    assert pd.isna(row_1002["location"])

    # Configurable strategy: fill_unknown
    res_unk = clean_dataset(
        cafe_style_dirty_df,
        "cafe_sales",
        options={"missing_categorical_strategy": "fill_unknown"},
    )
    row_1002_unk = res_unk.cleaned_df.loc[
        res_unk.cleaned_df["transaction_id"].astype(str).str.upper() == "TXN_1002"
    ].iloc[0]
    assert row_1002_unk["item"] == "Unknown"
    assert row_1002_unk["payment_method"] == "Unknown"
    assert row_1002_unk["location"] == "Unknown"

    # 12. Original raw DataFrame must remain completely unmutated
    pd.testing.assert_frame_equal(cafe_style_dirty_df, raw_copy)


def test_invalid_numerical_values_and_placeholders_audit(cafe_style_dirty_df: pd.DataFrame):
    """8. Placeholders (UNKNOWN, ERROR, N/A) and negative numbers are detected, handled, and audited."""
    res = clean_dataset(cafe_style_dirty_df, "cafe_sales")
    report = res.report

    assert report["placeholders_replaced"] >= 4
    assert report["invalid_values_before"] > report["invalid_values_after"]
    assert "TXN_1006" not in set(res.cleaned_df["transaction_id"])
    assert "row_removal_breakdown" in report
    assert sum(report["row_removal_breakdown"].values()) == report["rows_removed"]


def test_date_conversion_and_invalid_date_removal(cafe_style_dirty_df: pd.DataFrame):
    """9. Valid dates are converted to datetime64 and invalid dates are removed & tracked."""
    res = clean_dataset(cafe_style_dirty_df, "cafe_sales")
    df = res.cleaned_df

    assert pd.api.types.is_datetime64_any_dtype(df["transaction_date"])
    assert "TXN_1005" not in set(df["transaction_id"])
    assert any("transaction_date" in k for k in res.report["row_removal_breakdown"])


def test_mathematical_consistency_recovery_and_validation(cafe_style_dirty_df: pd.DataFrame):
    """10. total_spent = quantity * price_per_unit recovers missing values and detects mismatches."""
    res = clean_dataset(cafe_style_dirty_df, "cafe_sales")
    df = res.cleaned_df

    # TXN_1003 had Total Spent='N/A', Quantity=4, Price Per Unit=2.5 -> recovered 10.0
    tx_ids = {str(v).upper() for v in df["transaction_id"]}
    assert "TXN_1003" in tx_ids
    assert float(df.loc[df["transaction_id"].astype(str).str.upper() == "TXN_1003", "total_spent"].iloc[0]) == pytest.approx(10.0)

    # TXN_1004 had Price Per Unit='UNKNOWN', Quantity=3, Total Spent=12.0 -> recovered 4.0
    assert "TXN_1004" in tx_ids
    assert float(df.loc[df["transaction_id"].astype(str).str.upper() == "TXN_1004", "price_per_unit"].iloc[0]) == pytest.approx(4.0)

    # Math audit reports 2 recovered values and >= 1 inconsistency (TXN_1007: 2 * 3 != 99, plus TXN_1006 before negative drop)
    math_vals = res.report["math_validations"]
    assert len(math_vals) == 1
    assert math_vals[0]["values_recovered"] >= 2
    assert math_vals[0]["inconsistencies_before"] >= 1

    # With fix_math_inconsistencies=True, TXN_1007 total_spent is corrected to 6.0
    res_fixed = clean_dataset(
        cafe_style_dirty_df,
        "cafe_sales",
        options={"fix_math_inconsistencies": True},
    )
    assert res_fixed.report["math_validations"][0]["inconsistencies_after"] == 0
    assert float(res_fixed.cleaned_df.loc[res_fixed.cleaned_df["transaction_id"].astype(str).str.upper() == "TXN_1007", "total_spent"].iloc[0]) == pytest.approx(6.0)


def test_raw_dataset_preserved_in_duckdb(cafe_duckdb_tool: DuckDBTool, cafe_style_dirty_df: pd.DataFrame):
    """12. Raw dataset is preserved immutably in <table_name>__raw alongside cleaned table."""
    with cafe_duckdb_tool._connect_read_only() as conn:
        raw_count = conn.execute('SELECT COUNT(*) FROM "cafe_sales__raw"').fetchone()[0]
        clean_count = conn.execute('SELECT COUNT(*) FROM "cafe_sales"').fetchone()[0]
    assert raw_count == len(cafe_style_dirty_df)
    assert clean_count < raw_count


# ---------------------------------------------------------------------------
# Objective 2 & 4 (1-6, 11): Schema Classification & SQL Validation Tests
# ---------------------------------------------------------------------------

def test_sql_validation_rejects_sum_on_varchar_and_identifiers(cafe_duckdb_tool: DuckDBTool):
    """1. SUM on VARCHAR, DATE, or identifier columns is rejected by SQL validation."""
    table_schema = cafe_duckdb_tool.get_table_schema_types()
    assert classify_column_role("transaction_id", table_schema["cafe_sales"]["transaction_id"]) == "identifier"

    with pytest.raises(SQLValidationError, match="identifier"):
        validate_sql('SELECT location, SUM("transaction_id") AS total_tx FROM "cafe_sales" GROUP BY location', table_schema=table_schema)

    with pytest.raises(SQLValidationError, match="VARCHAR"):
        validate_sql('SELECT SUM("location") FROM "cafe_sales"', table_schema=table_schema)

    with pytest.raises(SQLValidationError):
        validate_sql('SELECT SUM("transaction_date") FROM "cafe_sales"', table_schema=table_schema)


def test_sql_execution_valid_aggregations(cafe_duckdb_tool: DuckDBTool):
    """2, 3, 4, 5, 6. COUNT on VARCHAR, SUM on DECIMAL/DOUBLE, AVG, COUNT DISTINCT, GROUP BY succeed."""
    # 2. COUNT on VARCHAR
    r_cnt = cafe_duckdb_tool.execute_read_only('SELECT COUNT("transaction_id") AS cnt FROM "cafe_sales"')
    assert r_cnt[0]["cnt"] >= 1

    # 3. SUM on numerical column
    r_sum = cafe_duckdb_tool.execute_read_only('SELECT SUM("total_spent") AS rev FROM "cafe_sales"')
    assert float(r_sum[0]["rev"]) > 0

    # 4. AVG on numerical columns
    r_avg = cafe_duckdb_tool.execute_read_only('SELECT AVG("total_spent") AS avg_val, AVG("quantity") AS avg_qty FROM "cafe_sales"')
    assert float(r_avg[0]["avg_val"]) > 0
    assert float(r_avg[0]["avg_qty"]) > 0

    # 5. COUNT DISTINCT on transaction identifiers
    r_dist = cafe_duckdb_tool.execute_read_only('SELECT COUNT(DISTINCT "transaction_id") AS uniq_tx FROM "cafe_sales"')
    assert r_dist[0]["uniq_tx"] == r_cnt[0]["cnt"]

    # 6. Grouped aggregation
    r_grp = cafe_duckdb_tool.execute_read_only(
        'SELECT "location", COUNT("transaction_id") AS tx_cnt, SUM("total_spent") AS rev FROM "cafe_sales" GROUP BY "location" ORDER BY rev DESC'
    )
    assert len(r_grp) >= 2

    # Mixing aggregate and non-aggregated column without GROUP BY is rejected
    table_schema = cafe_duckdb_tool.get_table_schema_types()
    with pytest.raises(SQLValidationError, match="GROUP BY"):
        validate_sql('SELECT "location", SUM("total_spent") FROM "cafe_sales"', table_schema=table_schema)


def test_sql_correction_and_bounded_retries(cafe_duckdb_tool: DuckDBTool, tmp_path):
    """11. ExecutorAgent catches SUM(transaction_id) binder/validation error, corrects it, and succeeds within bounded retries."""
    neo4j = MagicMock()
    executor = ExecutorAgent(cafe_duckdb_tool, neo4j)

    # Simulate Planner returning bad SQL: SUM("transaction_id") for a transaction count question
    bad_plan = {
        "intent": "ranking_top_n",
        "tables": ["cafe_sales"],
        "columns": ["location", "total_transactions"],
        "sql_hint": 'SELECT "location", SUM("transaction_id") AS total_transactions FROM "cafe_sales" GROUP BY "location" ORDER BY total_transactions DESC',
        "is_aggregated": True,
    }
    state = {
        "question": "Which location has the highest number of transactions?",
        "plan": bad_plan,
        "schema_context": cafe_duckdb_tool.schema_context(),
    }
    out = executor.run(state)
    assert out["error"] is None
    assert out["final_sql"] is not None
    assert "COUNT" in out["final_sql"].upper()
    assert "SUM(\"transaction_id\")" not in out["final_sql"]
    assert out["retry_count"] >= 1
    assert len(out["results"]) >= 1

    # Also verify attempt_safe_sql_correction routes revenue intent to SUM(total_spent)
    schema = cafe_duckdb_tool.get_table_schema_types()
    corrected_rev = attempt_safe_sql_correction(
        'SELECT "location", SUM("transaction_id") AS rev FROM "cafe_sales" GROUP BY "location"',
        "Binder Error",
        schema,
        question="Which location generates the most revenue?",
    )
    assert corrected_rev is not None
    assert 'SUM("total_spent")' in corrected_rev


# ---------------------------------------------------------------------------
# Objective 3: Analytical Agent Intent & SQL Generation Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("question", "expected_sql_fragments"),
    [
        ("Which location has the highest number of transactions?", ["COUNT(", "GROUP BY", "location"]),
        ("Which location generates the most revenue?", ["SUM(", "total_spent", "GROUP BY", "location"]),
        ("What is the average transaction value?", ["AVG(", "total_spent"]),
        ("Which product sells the most?", ["SUM(", "quantity", "GROUP BY", "item"]),
        ("How does revenue change monthly?", ["DATE_TRUNC('month'", "SUM(", "total_spent", "GROUP BY"]),
        ("What percentage of transactions use each payment method?", ["COUNT(", "OVER ()", "GROUP BY", "payment_method"]),
    ],
)
def test_analytical_agent_questions_generate_accurate_sql(
    cafe_duckdb_tool: DuckDBTool,
    question: str,
    expected_sql_fragments: list[str],
):
    """Verify PlannerAgent + ExecutorAgent accurately answer all 6 analytical question types without LLM."""
    planner = PlannerAgent(cafe_duckdb_tool, model="llama3.2", base_url="http://localhost:11434")
    executor = ExecutorAgent(cafe_duckdb_tool, MagicMock())

    plan_state = planner.run({"question": question})
    sql = plan_state["plan"]["sql_hint"]
    for frag in expected_sql_fragments:
        assert frag.lower() in sql.lower(), f"Expected {frag!r} in SQL {sql!r} for question {question!r}"

    exec_state = executor.run(plan_state)
    assert exec_state["error"] is None, f"Execution failed for {question!r}: {exec_state.get('error')}"
    assert len(exec_state["results"]) >= 1
