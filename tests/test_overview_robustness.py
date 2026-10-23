"""Tests for PlannerAgent overview detection and AnalyzerAgent overview prompt robustness."""

import pytest
from app.agents.planner import PlannerAgent
from app.agents.analyzer import AnalyzerAgent


def test_planner_is_overview_question_variations():
    """Verify that broad walkthroughs and questions from questions.yaml trigger overview shortcut."""
    overview_queries = [
        # Questions from tests/eval/questions.yaml
        "What is this dataset about?",
        "Give me a comprehensive overview of the dataset.",
        "What columns, data types, and metrics are present?",
        "Summarize the main purpose and key characteristics of the uploaded data.",
        "What domain does this dataset belong to and what questions can I ask?",
        # Natural variations
        "what's this dataset about?",
        "what is this data about",
        "what does this dataset contain?",
        "what is in this dataset?",
        "what's in the data?",
        "give me an overview",
        "can you give me an overview of this data?",
        "provide a summary of the dataset",
        "describe the dataset",
        "explain this dataset",
        "tell me about this data",
        "walk me through the dataset",
        "explore this dataset",
        "what did I upload?",
        "what data do we have?",
        "what am I looking at?",
        "what kind of data is this?",
        "what type of dataset is this?",
        "overview",
        "dataset overview",
        "data summary",
    ]

    for q in overview_queries:
        assert PlannerAgent._is_overview_question(q), f"Failed to detect overview question: {q}"


def test_planner_is_overview_question_non_overviews():
    """Ensure standard SQL analytical queries are NOT routed as overview questions."""
    non_overview_queries = [
        "What is the average salary of employees?",
        "Show me top 5 products by revenue",
        "How many orders were placed in March 2023?",
        "Which department has the highest budget?",
        "Is there an anomaly in sales amounts?",
        "Count the number of active users",
        "What is the correlation between price and quantity?",
    ]

    for q in non_overview_queries:
        assert not PlannerAgent._is_overview_question(q), f"Incorrectly flagged as overview: {q}"


def test_analyzer_format_overview_context():
    """Verify _format_overview_context formats clean markdown text rather than raw dictionaries."""
    sample_overview = {
        "tables": [
            {
                "name": "sales_data",
                "row_count": 5000,
                "columns": [
                    {"name": "order_id", "type": "INTEGER"},
                    {"name": "order_date", "type": "DATE"},
                    {"name": "customer_city", "type": "VARCHAR"},
                    {"name": "revenue", "type": "DOUBLE"},
                    {"name": "status", "type": "VARCHAR"},
                ],
                "sample": [
                    {"order_id": 1, "order_date": "2023-01-01", "customer_city": "NY", "revenue": 100.0, "status": "shipped"},
                    {"order_id": 2, "order_date": "2023-01-02", "customer_city": "LA", "revenue": 200.0, "status": "delivered"},
                ],
            }
        ],
        "classification": {
            "dataset_type": "sales",
            "key_entity": "order transaction",
            "reasoning": "Contains order_id, customer_city, and revenue metrics.",
        },
    }

    context = AnalyzerAgent._format_overview_context(sample_overview)
    assert "Domain Classification: Sales" in context
    assert "Each row represents: a order transaction"
    assert "Table: `sales_data` | Total Rows: 5,000 | Total Columns: 5"
    assert "Numeric & KPI Metrics" in context
    assert "`revenue` (DOUBLE)" in context
    assert "Dates & Timestamps" in context
    assert "`order_date` (DATE)" in context
    assert "Sample Data (First 3 Records):" in context
    assert "Record 1: order_id: 1 | order_date: 2023-01-01" in context
    # Ensure it's not a raw stringified python dict representation of overview
    assert "{'tables':" not in context


def test_analyzer_is_valid_overview_answer():
    """Verify validation catches bad answers, invented Python code, and refusals."""
    # Good natural language answer
    good_answer = (
        "**This is a Sales & Transactions dataset** containing 5,000 records across 5 columns.\n\n"
        "### Key Characteristics\n"
        "- **Domain**: E-Commerce Sales\n"
        "- **Size**: 5,000 rows × 5 columns\n"
        "- **Primary Entity**: Each row represents an individual order.\n\n"
        "### Core Column Categories\n"
        "- `order_id`: Identifier\n"
        "- `revenue`: KPI Metric\n\n"
        "### Analytical Potential\n"
        "You can analyze total revenue, regional order volume, and fulfillment trends."
    )
    assert AnalyzerAgent._is_valid_overview_answer(good_answer, {})

    # Bad answer 1: Python code block
    code_answer = (
        "To inspect what this dataset is about, you can use Python:\n\n"
        "```python\n"
        "import pandas as pd\n"
        "df = pd.read_csv('data.csv')\n"
        "df['order_date'] = pd.to_datetime(df['order_date'])\n"
        "print(df.info())\n"
        "```"
    )
    assert not AnalyzerAgent._is_valid_overview_answer(code_answer, {})

    # Bad answer 2: SQL query script
    sql_answer = (
        "Here is the SQL query to get an overview of the dataset:\n\n"
        "```sql\n"
        "SELECT * FROM sales_data LIMIT 10;\n"
        "```"
    )
    assert not AnalyzerAgent._is_valid_overview_answer(sql_answer, {})

    # Bad answer 3: Refusal / vague cop-out
    refusal_answer = "You didn't specify which column or question you would like to explore."
    assert not AnalyzerAgent._is_valid_overview_answer(refusal_answer, {})

    # Bad answer 4: Too short
    assert not AnalyzerAgent._is_valid_overview_answer("This is a sales dataset.", {})


def test_timestamp_serialization_safety():
    """Verify that pd.Timestamp, datetime, and numpy types serialize cleanly to JSON."""
    import json
    import pandas as pd
    import numpy as np
    from app.mcp.duckdb_tool import frame_to_serializable_records
    from app.analysis.dataclasses import Report, AnalysisResult, ChartSpec
    from fastapi.encoders import jsonable_encoder

    # 1. Test frame_to_serializable_records
    df = pd.DataFrame({
        "id": [np.int64(101), np.int64(102)],
        "created_at": [pd.Timestamp("2024-01-15 10:30:00"), pd.Timestamp("2024-02-20 14:45:00")],
        "amount": [np.float64(49.99), np.float64(99.99)],
        "cancelled_at": [pd.NaT, pd.Timestamp("2024-03-01 09:00:00")],
    })
    records = frame_to_serializable_records(df)
    # Must serialize with standard json.dumps
    dumped = json.dumps(records)
    assert "2024-01-15T10:30:00" in dumped
    assert records[1]["cancelled_at"] == "2024-03-01T09:00:00"
    assert records[0]["cancelled_at"] is None

    # 2. Test Report.to_dict with Timestamp columns
    result = AnalysisResult(
        section_title="Cohort",
        content="Cohort breakdown",
        table=df,
        insight="Insight",
        charts=[ChartSpec(chart_type="line", title="Trend", x="created_at", y="amount", data=df)],
    )
    report = Report(
        title="Test Report",
        dataset_type="subscription",
        key_entity="customer",
        executive_summary="Summary",
        key_metrics={"total": 2},
        sections=[result],
        recommendations=[],
        data_limitations=[],
        charts=result.charts,
    )
    rep_dict = report.to_dict()
    dumped_rep = json.dumps(rep_dict)
    assert "2024-01-15T10:30:00" in dumped_rep

    # 3. Test jsonable_encoder with custom_encoder
    state_like_dict = {
        "question": "What is this dataset about?",
        "results": [{"timestamp": pd.Timestamp("2024-05-01 12:00:00")}],
        "overview": {"sample": [{"dt": pd.Timestamp("2024-06-01 08:00:00")}]},
    }
    encoded = jsonable_encoder(state_like_dict, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    assert json.dumps(encoded)

