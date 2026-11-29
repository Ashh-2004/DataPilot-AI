"""Dataclasses for universal auto-analysis pipeline, task specification, and report generation."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import pandas as pd


@dataclass
class ChartSpec:
    """Specification for Plotly chart rendering."""

    chart_type: str  # "line" | "bar" | "histogram" | "scatter" | "heatmap" | "box" | "pie" | "area"
    title: str
    x: str
    y: str | list[str]
    color: str | None = None
    data: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class AnalysisTask:
    """Task specification for dynamic analysis planning."""

    name: str
    description: str
    required_columns: list[str]
    analysis_fn: Callable[..., "AnalysisResult"]


@dataclass
class AnalysisResult:
    """Outcome of a single analysis task execution."""

    section_title: str
    content: str  # Plain English findings
    table: pd.DataFrame | None = None
    insight: str = ""  # Single most important finding
    charts: list[ChartSpec] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str | None = None


def _df_to_serializable_records(df: pd.DataFrame | None) -> list[dict[str, Any]] | None:
    if df is None:
        return None
    records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
    for row in records:
        for k, v in row.items():
            if isinstance(v, (pd.Timestamp, pd.Timedelta)):
                row[k] = v.isoformat() if hasattr(v, "isoformat") else str(v)
            elif hasattr(v, "isoformat") and callable(getattr(v, "isoformat")):
                row[k] = v.isoformat()
            elif hasattr(v, "item") and callable(getattr(v, "item")):
                try:
                    row[k] = v.item()
                except Exception:
                    pass
    return records


@dataclass
class Report:
    """Final assembled executive dataset report."""

    title: str
    dataset_type: str
    key_entity: str
    executive_summary: str
    key_metrics: dict[str, Any]
    sections: list[AnalysisResult]
    recommendations: list[str]
    data_limitations: list[str]
    charts: list[ChartSpec]
    generated_at: datetime = field(default_factory=datetime.now)
    profile: dict[str, Any] = field(default_factory=dict)
    classification: dict[str, Any] = field(default_factory=dict)
    knowledge_graph: dict[str, Any] = field(default_factory=dict)
    quality_health: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            self.__dict__[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.to_dict()

    def keys(self):
        return self.to_dict().keys()

    def values(self):
        return self.to_dict().values()

    def items(self):
        return self.to_dict().items()

    def to_dict(self) -> dict[str, Any]:
        """Convert Report to JSON-serializable dictionary."""
        return {
            "title": self.title,
            "dataset_type": self.dataset_type,
            "key_entity": self.key_entity,
            "executive_summary": self.executive_summary,
            "key_metrics": self.key_metrics,
            "sections": [
                {
                    "section_title": s.section_title,
                    "content": s.content,
                    "table": _df_to_serializable_records(s.table),
                    "insight": s.insight,
                    "charts": [
                        {
                            "chart_type": c.chart_type,
                            "title": c.title,
                            "x": c.x,
                            "y": c.y,
                            "color": c.color,
                            "data": _df_to_serializable_records(c.data) if isinstance(c.data, pd.DataFrame) else [],
                        }
                        for c in (s.charts or [])
                    ],
                    "skipped": s.skipped,
                    "skip_reason": s.skip_reason,
                }
                for s in self.sections
            ],
            "recommendations": self.recommendations,
            "data_limitations": self.data_limitations,
            "charts": [
                {
                    "chart_type": c.chart_type,
                    "title": c.title,
                    "x": c.x,
                    "y": c.y,
                    "color": c.color,
                    "data": _df_to_serializable_records(c.data) if isinstance(c.data, pd.DataFrame) else [],
                }
                for c in self.charts
            ],
            "profile": self.profile,
            "classification": self.classification,
            "knowledge_graph": self.knowledge_graph,
            "quality_health": self.quality_health or self.profile.get("quality_health", {}),
            "generated_at": self.generated_at.isoformat(),
        }

