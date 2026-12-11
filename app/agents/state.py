"""Typed state shared by the three DataPilot LangGraph nodes."""

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    """State passed explicitly between pipeline agents."""

    question: str
    original_question: str  # before follow-up rewriting
    history: list[dict[str, str]]
    table_name: str | None  # optional active dataset selected in UI
    dataset_overview: dict[str, Any]
    plan: dict[str, Any]
    results: list[dict[str, Any]]
    columns: list[str]
    answer: str
    key_insights: list[str]
    limitations: list[str]
    recommendations: list[str]
    follow_up_questions: list[str]
    insight: str
    sql_explanation: str | None
    ambiguity_warnings: list[str]
    chart: dict[str, Any] | None
    anomaly: bool
    anomaly_details: dict[str, Any] | None
    anomaly_result: dict[str, Any]
    error: str | None

    # --- Retry / debug fields (Goal 2) ---
    sql_attempts: list[dict[str, Any]]  # log of each SQL attempt
    retry_count: int
    final_sql: str | None
    schema_context: str  # injected schema profile text
    is_aggregated: bool
    forecast_result: dict[str, Any]
    segment_risks: list[dict[str, Any]]
