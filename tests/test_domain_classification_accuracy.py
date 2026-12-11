"""Tests for unified, deterministic domain classification, LLM guardrails, persistence, and user overrides."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import duckdb

from app.agents.analyzer import AnalyzerAgent
from app.mcp.duckdb_tool import DuckDBTool
from app.services.domain_classifier import classify_domain


def test_cafe_sales_classifies_as_retail_sales_not_finance() -> None:
    columns = [
        "transaction_id",
        "item",
        "quantity",
        "price_per_unit",
        "total_spent",
        "payment_method",
        "location",
        "transaction_date",
    ]
    dtypes = {
        "transaction_id": "VARCHAR",
        "item": "VARCHAR",
        "quantity": "INTEGER",
        "price_per_unit": "DOUBLE",
        "total_spent": "DOUBLE",
        "payment_method": "VARCHAR",
        "location": "VARCHAR",
        "transaction_date": "DATE",
    }
    sample_rows = [
        {
            "transaction_id": "txn_1961373",
            "item": "Coffee",
            "quantity": 2,
            "price_per_unit": 2.0,
            "total_spent": 4.0,
            "payment_method": "Credit Card",
            "location": "Takeaway",
            "transaction_date": "2023-09-08",
        }
    ]
    res = classify_domain(columns, dtypes, sample_rows, table_name="uploaded_table_1", use_llm=False)
    assert res["domain"] == "Retail / Sales"
    assert res["subdomain"] == "Cafe Sales"
    assert res["analytical_context"] == "Transaction Analytics"


def test_target_domains_without_hardcoded_dataset_names() -> None:
    # Telco Customer Churn -> Telecommunications
    telco = classify_domain(
        [
            "customerid",
            "gender",
            "tenure_months",
            "phone_service",
            "multiple_lines",
            "internet_service",
            "monthly_charges",
            "total_charges",
            "churn_value",
            "churn_score",
        ],
        {"customerid": "VARCHAR", "tenure_months": "INTEGER", "monthly_charges": "DOUBLE", "total_charges": "DOUBLE"},
        [{"customerid": "C-1", "internet_service": "Fiber optic", "tenure_months": 12}],
        table_name="dataset_a",
        use_llm=False,
    )
    assert telco["domain"] == "Telecommunications"

    # Banking transactions -> Banking / Finance
    banking = classify_domain(
        ["transaction_id", "account_id", "account_type", "balance", "deposit", "withdrawal", "branch"],
        {"transaction_id": "VARCHAR", "account_id": "VARCHAR", "balance": "DOUBLE", "deposit": "DOUBLE"},
        [{"account_type": "Checking", "balance": 1200.50}],
        table_name="dataset_b",
        use_llm=False,
    )
    assert banking["domain"] == "Banking / Finance"

    # Financial statements -> Corporate Finance
    corp_fin = classify_domain(
        ["fiscal_year", "quarter", "total_assets", "total_liabilities", "equity", "ebitda", "net_income", "operating_cash_flow"],
        {"fiscal_year": "INTEGER", "total_assets": "DOUBLE", "ebitda": "DOUBLE", "net_income": "DOUBLE"},
        [{"fiscal_year": 2025, "quarter": "Q4", "ebitda": 4200000.0}],
        table_name="dataset_c",
        use_llm=False,
    )
    assert corp_fin["domain"] == "Corporate Finance"

    # Marketing campaign data -> Marketing
    marketing = classify_domain(
        ["campaign_id", "campaign_name", "channel", "impressions", "clicks", "conversions", "ad_spend", "ctr"],
        {"campaign_id": "VARCHAR", "impressions": "INTEGER", "clicks": "INTEGER", "ad_spend": "DOUBLE"},
        [{"campaign_name": "Spring Launch", "channel": "Paid Search", "impressions": 50000}],
        table_name="dataset_d",
        use_llm=False,
    )
    assert marketing["domain"] == "Marketing"

    # Entertainment touring revenue -> Entertainment / Revenue Analytics
    touring = classify_domain(
        ["rank", "artist", "tour_title", "actual_gross", "adjusted_gross_in_2022_dollars", "shows", "average_gross", "year_s"],
        {"rank": "INTEGER", "artist": "VARCHAR", "actual_gross": "BIGINT", "shows": "INTEGER"},
        [{"artist": "Taylor Swift", "tour_title": "The Eras Tour", "shows": 60}],
        table_name="dataset_e",
        use_llm=False,
    )
    assert touring["domain"] == "Entertainment / Revenue Analytics"


def test_monetary_columns_alone_do_not_trigger_finance() -> None:
    res = classify_domain(
        ["record_id", "price", "amount", "total_spent", "fee", "notes"],
        {"record_id": "VARCHAR", "price": "DOUBLE", "amount": "DOUBLE", "total_spent": "DOUBLE", "fee": "DOUBLE"},
        [{"record_id": "R1", "price": 10.0, "amount": 2, "total_spent": 20.0}],
        table_name="generic_monetary",
        use_llm=False,
    )
    assert res["domain"] not in {"Banking / Finance", "Corporate Finance", "Accounting / Ledger", "Financial Markets"}


def test_llm_ungrounded_finance_override_on_cafe_sales() -> None:
    columns = ["transaction_id", "item", "quantity", "price_per_unit", "total_spent", "payment_method", "location", "transaction_date"]
    dtypes = {c: "VARCHAR" for c in columns}
    sample_rows = [{"item": "Coffee", "quantity": 2, "price_per_unit": 2.0, "total_spent": 4.0, "location": "Takeaway"}]

    bad_llm_resp = MagicMock()
    bad_llm_resp.content = (
        '{"domain": "Finance", "subdomain": "Transactions", "analytical_context": "Finance", '
        '"confidence": 0.72, "evidence": ["transaction_id"], "reason": "Has transactions", '
        '"likely_kpis": ["total_spent"], "likely_dimensions": ["payment_method"], '
        '"suggested_questions": ["Q1", "Q2", "Q3", "Q4", "Q5"]}'
    )

    with patch("app.services.domain_classifier.ChatOllama") as mock_ollama:
        mock_ollama.return_value.invoke.return_value = bad_llm_resp
        res = classify_domain(columns, dtypes, sample_rows, table_name="cafe_tbl", use_llm=True)

    assert res["domain"] == "Retail / Sales"
    assert res["subdomain"] == "Cafe Sales"


def test_classification_persistence_and_user_override(tmp_path) -> None:
    db_path = str(tmp_path / "test_cls.duckdb")
    with duckdb.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE cafe_pos (transaction_id VARCHAR, item VARCHAR, quantity INTEGER, "
            "price_per_unit DOUBLE, total_spent DOUBLE, payment_method VARCHAR, location VARCHAR, transaction_date DATE);"
            "INSERT INTO cafe_pos VALUES ('t1', 'Coffee', 2, 2.0, 4.0, 'Cash', 'Takeaway', DATE '2023-09-08');"
        )

    tool = DuckDBTool(db_path)

    with patch("app.services.domain_classifier.classify_domain") as mock_classify:
        mock_classify.return_value = {
            "domain": "Retail / Sales",
            "subdomain": "Cafe Sales",
            "analytical_context": "Transaction Analytics",
            "confidence": 0.92,
            "evidence": ["item", "quantity", "price_per_unit"],
            "reason": "POS retail transaction schema",
            "likely_kpis": ["total_spent"],
            "likely_dimensions": ["item"],
            "suggested_questions": ["Q1", "Q2", "Q3", "Q4", "Q5"],
            "source": "heuristic",
            "is_override": False,
        }
        first = tool.get_or_compute_domain_classification("cafe_pos", use_llm=False)
        second = tool.get_or_compute_domain_classification("cafe_pos", use_llm=False)
        assert mock_classify.call_count == 1
        assert first["domain"] == "Retail / Sales"
        assert second["domain"] == "Retail / Sales"

        # User override persists and blocks automatic overwrite
        overridden = tool.override_domain_classification(
            table_name="cafe_pos",
            domain="Marketing",
            subdomain="Cafe Loyalty",
            analytical_context="Customer Retention",
            reason="Loyalty campaign analysis",
        )
        assert overridden["domain"] == "Marketing"
        assert overridden["subdomain"] == "Cafe Loyalty"
        assert overridden["is_override"] is True
        assert overridden["source"] == "user_override"

        after_override = tool.get_or_compute_domain_classification("cafe_pos", force_recalculate=True, use_llm=False)
        assert after_override["domain"] == "Marketing"
        assert after_override["is_override"] is True
        assert mock_classify.call_count == 1

    # AnalyzerAgent uses persisted domain in overview
    analyzer = AnalyzerAgent(model="llama3.2", base_url="http://localhost:11434", webhook_url="")
    overview_res = analyzer._overview_fallback({
        "tables": [{"name": "cafe_pos", "row_count": 1, "columns": [{"name": "item", "type": "VARCHAR"}], "sample": []}],
        "domain": after_override,
    })
    assert "Marketing (Cafe Loyalty)" in overview_res["answer"]
