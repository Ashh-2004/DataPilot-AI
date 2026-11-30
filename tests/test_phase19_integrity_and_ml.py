"""Phase 19 regression tests: DuckDB write concurrency, upload/cleaning integrity, and ML reliability."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.mcp.duckdb_tool import DuckDBTool
from app.ml.anomaly_detector import AnomalyDetector
from app.ml.churn_predictor import ChurnPredictor
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.root_cause import RootCauseAnalyzer
from app.ml.segmentation import CustomerSegmenter
from app.services.cleaning import clean_dataset
from app.services.ingestion import IngestionError, validate_file_extension


def test_concurrent_duckdb_writes_and_reads(tmp_path):
    db_path = str(tmp_path / "concurrent19.duckdb")
    duck = DuckDBTool(db_path)

    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    csv_a.write_text("id,val\n1,10\n2,20\n", encoding="utf-8")
    csv_b.write_text("id,val\n3,30\n4,40\n", encoding="utf-8")
    duck.load_file(str(csv_a), "table_a")

    def _writer():
        return duck.load_file(str(csv_b), "table_b")

    def _reader():
        return duck.execute_read_only('SELECT COUNT(*) AS cnt FROM "table_a"')

    with patch("app.services.domain_classifier.ChatOllama.invoke", side_effect=RuntimeError("offline")):
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_w = pool.submit(_writer)
            f_r1 = pool.submit(_reader)
            f_r2 = pool.submit(_reader)
            assert f_w.result() == 2
            assert f_r1.result() == [{"cnt": 2}]
            assert f_r2.result() == [{"cnt": 2}]

    assert "table_a" in duck.list_user_tables(force_refresh=True)
    assert "table_b" in duck.list_user_tables(force_refresh=True)


def test_failed_upload_leaves_no_orphaned_raw_table_and_rejects_xls(tmp_path):
    with pytest.raises(IngestionError) as exc_info:
        validate_file_extension("legacy.xls")
    assert exc_info.value.status_code == 415

    db_path = str(tmp_path / "rollback19.duckdb")
    duck = DuckDBTool(db_path)
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("id,val\n1,10\n2,20\n", encoding="utf-8")

    with patch("app.mcp.duckdb_tool.clean_dataset", side_effect=RuntimeError("cleaning crashed")):
        with pytest.raises(RuntimeError, match="cleaning crashed"):
            duck.load_file(str(csv_path), "bad_tbl")

    assert "bad_tbl" not in duck.list_tables()
    assert "bad_tbl__raw" not in duck.list_tables()


def test_cleaning_preserves_row_alignment_and_drops_whitespace_only_rows():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "keep_col": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        "ws_col": ["x", "   ", "y", "z", "m", "n", "o", "p", "q", "r"],
    })
    # Simulate databroom dropping row index 1 (10% < 20% threshold) AND dropping keep_col
    dropped_df = df.drop(index=[1]).drop(columns=["keep_col"]).reset_index(drop=True)
    # Wait: if databroom keeps original index (index [0,2,3..9]), loc alignment matches exact rows
    dropped_indexed = df.drop(index=[1]).drop(columns=["keep_col"])

    class _MockBroom:
        def __init__(self, frame):
            self._frame = frame
        def clean_all(self):
            return None
        def get_df(self):
            return self._frame
        def get_history(self):
            return []

    with patch("databroom.Broom", side_effect=lambda _: _MockBroom(dropped_indexed)):
        res = clean_dataset(df, "align_test")

    assert list(res.cleaned_df["id"]) == [1, 3, 4, 5, 6, 7, 8, 9, 10]
    assert list(res.cleaned_df["keep_col"]) == ["a", "c", "d", "e", "f", "g", "h", "i", "j"]

    # Whitespace-only row must be dropped
    ws_df = pd.DataFrame({"a": ["ok", "   "], "b": ["val", "\t "]})
    with patch("databroom.Broom", side_effect=lambda _: _MockBroom(ws_df)):
        ws_res = clean_dataset(ws_df, "ws_test")
    assert len(ws_res.cleaned_df) == 1


def test_ml_modules_handle_inf_nan_nullable_targets_and_empty_inputs():
    # Empty & insufficient inputs
    empty_df = pd.DataFrame()
    assert AnomalyDetector().detect(empty_df)["has_anomaly"] is False
    assert AnomalyDetector().detect(empty_df)["method"] == "skipped"
    assert TimeSeriesForecaster.forecast(empty_df, "d", "v")["status"] == "skipped"
    assert CustomerSegmenter.segment(empty_df)["status"] == "skipped"
    assert ChurnPredictor.predict(empty_df)["status"] == "skipped"
    assert RootCauseAnalyzer.analyze(empty_df, "v")["status"] == "skipped"

    # Forecaster with inf and identical date_col == value_col
    fc_df = pd.DataFrame({
        "dt": pd.date_range("2025-01-01", periods=8, freq="ME"),
        "val": [100.0, np.inf, 120.0, 130.0, -np.inf, 150.0, 160.0, 170.0],
    })
    assert TimeSeriesForecaster.forecast(fc_df, "dt", "dt")["status"] == "skipped"
    fc_out = TimeSeriesForecaster.forecast(fc_df, "dt", "val", horizon=2)
    assert fc_out["status"] == "completed"

    # Segmenter with inf, missing, non-numeric, and constant explicit feature_cols
    seg_df = pd.DataFrame({
        "f1": [1.0, 2.0, np.inf, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0, 14.0],
        "f2": [2.0, 4.0, 6.0, -np.inf, 10.0, 20.0, 22.0, 24.0, 26.0, 28.0],
        "const_col": [5.0] * 10,
        "text_col": ["a"] * 10,
    })
    res_missing = CustomerSegmenter.segment(seg_df, feature_cols=["f1", "does_not_exist"])
    assert res_missing["status"] == "skipped" and "does_not_exist" in res_missing["reason"]

    res_non_num = CustomerSegmenter.segment(seg_df, feature_cols=["f1", "text_col"])
    assert res_non_num["status"] == "skipped" and "text_col" in res_non_num["reason"]

    res_const = CustomerSegmenter.segment(seg_df, feature_cols=["f1", "const_col"])
    assert res_const["status"] == "skipped" and "const_col" in res_const["reason"]

    assert CustomerSegmenter.segment(seg_df)["status"] == "completed"

    # ChurnPredictor with nullable float 0/1/NaN target and inf features
    churn_df = pd.DataFrame({
        "churn": [0.0, 1.0, np.nan] * 8,
        "spend": [10.0, 90.0, np.inf] * 8,
        "tenure": [float(i) for i in range(24)],
    })
    churn_out = ChurnPredictor.predict(churn_df, target_col="churn")
    assert churn_out["status"] == "completed"


def test_reset_database_preserves_db_file_and_clears_tables(tmp_path):
    db_file = tmp_path / "reset19.duckdb"
    duck = DuckDBTool(str(db_file))
    csv_path = tmp_path / "items.csv"
    csv_path.write_text("id,val\n1,10\n", encoding="utf-8")

    with patch("app.services.domain_classifier.ChatOllama.invoke", side_effect=RuntimeError("offline")):
        duck.load_file(str(csv_path), "items")
    assert "items" in duck.list_user_tables(force_refresh=True)

    duck.reset_database()
    assert db_file.exists()
    assert duck.list_tables() == []
    assert duck.list_user_tables(force_refresh=True) == []


def test_table_scoped_cache_isolation_prevents_cross_dataset_collision(tmp_path):
    from app.agents.planner import PlannerAgent
    from app.analysis.pipeline import AutoAnalysisPipeline, MEMORY_CACHE, _CACHE_LOCK
    with _CACHE_LOCK:
        MEMORY_CACHE["dataset_profile:orders"] = {"row_count": 100}
        MEMORY_CACHE["dataset_classification:orders"] = {"dataset_type": "sales"}
        MEMORY_CACHE["dataset_profile:employees"] = {"row_count": 50}
        MEMORY_CACHE["dataset_classification:employees"] = {"dataset_type": "hr"}
        MEMORY_CACHE["dataset_profile"] = {"row_count": 50}
        MEMORY_CACHE["dataset_classification"] = {"dataset_type": "hr"}

    # Targeted table resolves to its own scoped metadata
    scoped = PlannerAgent._resolve_scoped_table("What is total amount in orders?", ["orders", "employees"])
    assert scoped == "orders"
    prof, cls, _ = PlannerAgent._load_cached_metadata(table_name=scoped, allow_global_fallback=False)
    assert prof == {"row_count": 100}
    assert cls == {"dataset_type": "sales"}

    # Unresolved multi-table query must NOT consume another table's global cache
    unresolved = PlannerAgent._resolve_scoped_table("Show top 5 records", ["orders", "employees"])
    assert unresolved is None
    u_prof, u_cls, u_smp = PlannerAgent._load_cached_metadata(table_name=unresolved, allow_global_fallback=False)
    assert (u_prof, u_cls, u_smp) == (None, None, None)

    # Single-table fallback remains preserved
    s_prof, s_cls, _ = PlannerAgent._load_cached_metadata(table_name="only_table", allow_global_fallback=True)
    assert s_prof == {"row_count": 50}
    assert s_cls == {"dataset_type": "hr"}

    # AutoAnalysisPipeline reuses DuckDBTool._lock when provided
    duck = DuckDBTool(str(tmp_path / "pipe_lock.duckdb"))
    pipe = AutoAnalysisPipeline(duckdb_path=duck.database_path, duckdb_tool=duck)
    df = pd.DataFrame({"id": [1, 2], "val": [10.0, 20.0]})
    pipe._load_into_duckdb(df, df, "pipe_tbl")
    assert "pipe_tbl" in duck.list_user_tables(force_refresh=True)
