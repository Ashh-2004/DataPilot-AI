"""Phase 5 tests: chart recommendation, KPI cards, hierarchical Region->Category->Product drill-down."""

import io
import pandas as pd
from fastapi.testclient import TestClient

from app.analysis.dataclasses import AnalysisResult, ChartSpec, Report
from app.api.main import app
from app.services.dashboard import (
    compute_kpi_cards,
    detect_hierarchy,
    recommend_chart_spec,
)


def test_chart_recommendation_types():
    # 1. Time series -> line
    ts_rows = [{"period": "2024-01", "revenue": 100}, {"period": "2024-02", "revenue": 150}]
    ts_spec = recommend_chart_spec(ts_rows, ["period", "revenue"])
    assert ts_spec["chart_type"] == "line"
    assert ts_spec["type"] == "line"

    # 2. Categorical + numeric -> bar
    cat_rows = [{"region": "North", "revenue": 500}, {"region": "South", "revenue": 300}]
    bar_spec = recommend_chart_spec(cat_rows, ["region", "revenue"])
    assert bar_spec["chart_type"] == "bar"

    # 3. Share question with <= 6 categories -> pie
    pie_spec = recommend_chart_spec(cat_rows, ["region", "revenue"], question="Show revenue share by region")
    assert pie_spec["chart_type"] == "pie"

    # 4. Two numeric columns -> scatter
    num_rows = [{"age": 25, "salary": 50000}, {"age": 35, "salary": 75000}]
    scat_spec = recommend_chart_spec(num_rows, ["age", "salary"])
    assert scat_spec["chart_type"] == "scatter"

    # 5. Single numeric column >= 5 rows -> histogram
    hist_rows = [{"amount": float(i * 10)} for i in range(6)]
    hist_spec = recommend_chart_spec(hist_rows, ["amount"])
    assert hist_spec["chart_type"] == "histogram"


def test_compute_kpi_cards_and_hierarchy_detection():
    df = pd.DataFrame({
        "region": ["North", "North", "South"],
        "category": ["Electronics", "Books", "Electronics"],
        "product": ["Laptop", "Novel", "Phone"],
        "revenue": [1000.0, 20.0, 500.0],
    })
    cards = compute_kpi_cards(df)
    assert cards[0] == {"label": "Rows", "value": "3"}
    assert cards[2] == {"label": "Total revenue", "value": "1,520.00"}

    hierarchy = detect_hierarchy(list(df.columns))
    assert hierarchy == ["region", "category", "product"]


def test_report_to_dict_preserves_section_charts():
    df = pd.DataFrame({"region": ["North", "South"], "revenue": [100, 200]})
    chart = ChartSpec(chart_type="bar", title="Revenue", x="region", y="revenue", data=df)
    rep = Report(
        title="Test",
        dataset_type="sales",
        key_entity="order",
        executive_summary="Summary",
        key_metrics={},
        sections=[AnalysisResult(section_title="S1", content="C1", charts=[chart])],
        recommendations=[],
        data_limitations=[],
        charts=[chart],
    )
    d = rep.to_dict()
    assert len(d["sections"][0]["charts"]) == 1
    assert d["sections"][0]["charts"][0]["chart_type"] == "bar"


def test_region_category_product_drilldown_and_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "dash_drill.duckdb"))
    csv_data = (
        "region,category,product,revenue\n"
        "North,Electronics,Laptop,1200\n"
        "North,Electronics,Phone,800\n"
        "North,Books,Novel,50\n"
        "South,Electronics,Tablet,400\n"
    )

    with TestClient(app) as client:
        client.post("/reset")
        up = client.post("/upload", files={"file": ("sales_drill.csv", io.BytesIO(csv_data.encode()), "text/csv")})
        assert up.status_code == 202
        job = up.json()
        assert client.get(job["status_url"]).json()["status"] == "completed"

        # Level 0: Region aggregation
        l0 = client.post(
            "/query/drilldown",
            json={"table_name": "sales_drill", "filters": {}, "group_by": "region", "metric_col": "revenue"},
        )
        assert l0.status_code == 200
        d0 = l0.json()
        assert d0["hierarchy"] == ["region", "category", "product"]
        assert len(d0["results"]) == 2
        assert d0["chart"]["chart_type"] == "bar"

        # Level 1: Drill into region = 'north' -> Category
        north_val = next(r["region"] for r in d0["results"] if str(r["region"]).lower() == "north")
        l1 = client.post(
            "/query/drilldown",
            json={
                "table_name": "sales_drill",
                "filters": {"region": north_val},
                "group_by": "category",
                "metric_col": "revenue",
            },
        )
        assert l1.status_code == 200
        d1 = l1.json()
        assert len(d1["results"]) == 2

        # Level 2: Drill into category = 'electronics' -> Product
        elec_val = next(r["category"] for r in d1["results"] if str(r["category"]).lower() == "electronics")
        l2 = client.post(
            "/query/drilldown",
            json={
                "table_name": "sales_drill",
                "filters": {"region": north_val, "category": elec_val},
                "group_by": "product",
                "metric_col": "revenue",
            },
        )
        assert l2.status_code == 200
        d2 = l2.json()
        assert len(d2["results"]) == 2

        # Level 3: Underlying records for selected product
        prod_val = d2["results"][0]["product"]
        l3 = client.post(
            "/query/drilldown",
            json={
                "table_name": "sales_drill",
                "filters": {"region": north_val, "category": elec_val, "product": prod_val},
                "group_by": None,
            },
        )
        assert l3.status_code == 200
        assert len(l3.json()["results"]) == 1

        # Invalid column rejected with 422
        bad = client.post(
            "/query/drilldown",
            json={"table_name": "sales_drill", "filters": {"nonexistent": "x"}},
        )
        assert bad.status_code == 422

        client.post("/reset")
