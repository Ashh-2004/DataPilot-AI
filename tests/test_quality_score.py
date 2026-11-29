"""Unit tests for DatasetProfiler quality_score method and health reporting."""

import numpy as np
import pandas as pd
import pytest

from app.analysis.dataset_profiler import DatasetProfiler


def test_quality_score_clean_dataset():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
            "amount": [10.5, 20.0, 30.5, 40.0, 50.5],
        }
    )
    profiler = DatasetProfiler()
    res = profiler.quality_score(df)

    assert isinstance(res, dict)
    assert res["score"] == 100.0
    assert res["missing_pct"] == 0.0
    assert res["duplicate_pct"] == 0.0
    assert res["duplicate_rows"] == 0
    assert res["type_issues"] == 0
    assert res["total_rows"] == 5
    assert res["total_columns"] == 3


def test_quality_score_with_missing_and_duplicates():
    # 4 rows, 2 columns => size = 8
    # 2 duplicate rows => duplicate_rows = 1 (1 duplicate of row 0)
    # 2 missing cells => missing_pct = (2 / 8) * 100 = 25.0%
    # duplicate_pct = (1 / 4) * 100 = 25.0%
    df = pd.DataFrame(
        {
            "a": [1, 2, None, 1],
            "b": [10, 20, 30, 10],
        }
    )
    # Row 0: 1, 10; Row 3: 1, 10 => 1 duplicate row
    profiler = DatasetProfiler()
    res = profiler.quality_score(df)

    assert res["total_rows"] == 4
    assert res["total_columns"] == 2
    assert res["duplicate_rows"] == 1
    assert res["duplicate_pct"] == 25.0
    # missing cells = 1 (only None in a) => 1 / 8 = 12.5%
    assert res["missing_pct"] == 12.5
    # score = 100 - (12.5 * 0.4) - (25.0 * 0.3) - 0 = 100 - 5.0 - 7.5 = 87.5
    assert res["score"] == 87.5


def test_quality_score_with_type_issues():
    # 5 rows, 2 columns
    # col a: 4 numbers, 1 string ('corrupt') => fails >95% consistency => type_issue = 1
    # col b: clean strings => 0 issues
    # type_issues = 1 / 2 * 100 * 0.3 = 15.0
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, "corrupt", 5],
            "b": ["a", "b", "c", "d", "e"],
        }
    )
    profiler = DatasetProfiler()
    res = profiler.quality_score(df)

    assert res["type_issues"] == 1
    # missing_pct = 0, duplicate_pct = 0
    # score = 100 - 0 - 0 - (1 / 2 * 100 * 0.3) = 100 - 15 = 85.0
    assert res["score"] == 85.0


def test_quality_score_clamped():
    # Massive missing values and duplicates to ensure clamping to 0
    df = pd.DataFrame(
        {
            "a": [None] * 50 + [1] * 50,
            "b": [None] * 100,
            "c": [None] * 100,
        }
    )
    res = DatasetProfiler().quality_score(df)
    assert 0.0 <= res["score"] <= 100.0


def test_quality_score_empty_df():
    df = pd.DataFrame()
    res = DatasetProfiler().quality_score(df)
    assert res["score"] == 100.0
    assert res["total_rows"] == 0
    assert res["total_columns"] == 0


def test_quality_score_static_and_instance_callable():
    df = pd.DataFrame({"x": [1, 2, 3]})
    # Calling on instance
    res1 = DatasetProfiler().quality_score(df)
    # Calling on class
    res2 = DatasetProfiler.quality_score(DatasetProfiler(), df)
    assert res1 == res2


def test_render_dataset_health():
    from unittest.mock import MagicMock, patch
    from app.frontend.streamlit_app import render_dataset_health

    with patch("streamlit.metric") as mock_metric, \
         patch("streamlit.columns") as mock_columns, \
         patch("streamlit.subheader") as mock_sub, \
         patch("streamlit.warning") as mock_warning, \
         patch("streamlit.success") as mock_success:

        mock_c1, mock_c2, mock_c3 = MagicMock(), MagicMock(), MagicMock()
        mock_columns.return_value = (mock_c1, mock_c2, mock_c3)

        # Test clean score >= 90
        clean_health = {
            "score": 95.0,
            "missing_pct": 1.2,
            "duplicate_rows": 0,
            "type_issues": 0,
        }
        render_dataset_health(clean_health)
        mock_sub.assert_called_with("Dataset Health")
        mock_metric.assert_called_with("Quality Score", "95/100")
        mock_c1.metric.assert_called_with("Missing Values %", "1.2%")
        mock_c2.metric.assert_called_with("Duplicate Rows", "0")
        mock_c3.metric.assert_called_with("Type Issues", "0")
        mock_success.assert_called_with("Dataset looks clean.")
        mock_warning.assert_not_called()

        # Reset mocks and test dirty score < 70
        mock_success.reset_mock()
        mock_warning.reset_mock()
        dirty_health = {
            "score": 55.4,
            "missing_pct": 20.0,
            "duplicate_rows": 15,
            "type_issues": 3,
        }
        render_dataset_health(dirty_health)
        mock_metric.assert_called_with("Quality Score", "55/100")
        mock_warning.assert_called_with("Dataset has quality issues. Consider cleaning before analysis.")
        mock_success.assert_not_called()

