"""Unit tests for extended file upload and loader logic."""

import io
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.main import app, load_uploaded_file
from app.frontend.streamlit_app import load_uploaded_dataframe


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "score": [95.5, 88.0, 92.3],
        }
    )


def test_load_csv(sample_df, tmp_path):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)

    df_api = load_uploaded_file(csv_path, "data.csv")
    df_ui = load_uploaded_dataframe(csv_path, "data.csv")

    assert len(df_api) == 3
    assert list(df_api.columns) == ["id", "name", "score"]
    assert len(df_ui) == 3


def test_load_excel_xlsx(sample_df, tmp_path):
    xlsx_path = tmp_path / "data.xlsx"
    sample_df.to_excel(xlsx_path, index=False, engine="openpyxl")

    df_api = load_uploaded_file(xlsx_path, "data.xlsx")
    df_ui = load_uploaded_dataframe(xlsx_path, "data.xlsx")

    assert len(df_api) == 3
    assert list(df_api.columns) == ["id", "name", "score"]
    assert len(df_ui) == 3


def test_load_parquet(sample_df, tmp_path):
    parquet_path = tmp_path / "data.parquet"
    sample_df.to_parquet(parquet_path, engine="pyarrow")

    df_api = load_uploaded_file(parquet_path, "data.parquet")
    df_ui = load_uploaded_dataframe(parquet_path, "data.parquet")

    assert len(df_api) == 3
    assert list(df_api.columns) == ["id", "name", "score"]
    assert len(df_ui) == 3


def test_load_json_records(sample_df, tmp_path):
    json_path = tmp_path / "data.json"
    sample_df.to_json(json_path, orient="records")

    df_api = load_uploaded_file(json_path, "data.json")
    df_ui = load_uploaded_dataframe(json_path, "data.json")

    assert len(df_api) == 3
    assert list(df_api.columns) == ["id", "name", "score"]
    assert len(df_ui) == 3


def test_load_json_fallback(sample_df, tmp_path):
    json_path = tmp_path / "data_columns.json"
    sample_df.to_json(json_path, orient="columns")

    df_api = load_uploaded_file(json_path, "data_columns.json")
    df_ui = load_uploaded_dataframe(json_path, "data_columns.json")

    assert len(df_api) == 3
    assert list(df_api.columns) == ["id", "name", "score"]
    assert len(df_ui) == 3


def test_api_upload_endpoint_accepts_extensions(sample_df, tmp_path):
    client = TestClient(app)

    # 1. Test CSV
    csv_buf = io.BytesIO()
    sample_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    res_csv = client.post("/upload", files={"file": ("test.csv", csv_buf, "text/csv")})
    assert res_csv.status_code == 202

    # 2. Test XLSX
    xlsx_buf = io.BytesIO()
    sample_df.to_excel(xlsx_buf, index=False, engine="openpyxl")
    xlsx_buf.seek(0)
    res_xlsx = client.post("/upload", files={"file": ("test.xlsx", xlsx_buf, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert res_xlsx.status_code == 202

    # 3. Test Parquet
    parquet_buf = io.BytesIO()
    sample_df.to_parquet(parquet_buf, engine="pyarrow")
    parquet_buf.seek(0)
    res_parquet = client.post("/upload", files={"file": ("test.parquet", parquet_buf, "application/octet-stream")})
    assert res_parquet.status_code == 202

    # 4. Test JSON
    json_buf = io.BytesIO()
    sample_df.to_json(json_buf, orient="records")
    json_buf.seek(0)
    res_json = client.post("/upload", files={"file": ("test.json", json_buf, "application/json")})
    assert res_json.status_code == 202

    # 5. Test Unsupported (.txt)
    txt_buf = io.BytesIO(b"hello world")
    res_txt = client.post("/upload", files={"file": ("test.txt", txt_buf, "text/plain")})
    assert res_txt.status_code == 415

