"""Phase 1 tests: robust ingestion, validation, limits, audit trail, raw-vs-clean, and preview approval."""

import io
import json
import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.services.cleaning import clean_dataset
from app.services.ingestion import IngestionError, load_tabular_file


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        test_client.post("/reset")
        yield test_client
        test_client.post("/reset")


def test_csv_encoding_and_delimiter_detection(tmp_path):
    # Semicolon-delimited cp1252 CSV with accented characters
    csv_path = tmp_path / "euro_sales.csv"
    content = "id;customer;amount\n1;René;100.5\n2;José;250.0\n"
    csv_path.write_bytes(content.encode("cp1252"))

    res = load_tabular_file(csv_path)
    assert res.delimiter == ";"
    assert res.encoding in ("cp1252", "latin-1")
    assert list(res.df.columns) == ["id", "customer", "amount"]
    assert len(res.df) == 2

    # Tab-delimited UTF-8 BOM CSV
    tsv_path = tmp_path / "tab_data.csv"
    tsv_path.write_bytes("col_a\tcol_b\n10\t20\n".encode("utf-8-sig"))
    res_tsv = load_tabular_file(tsv_path)
    assert res_tsv.delimiter == "\t"
    assert res_tsv.encoding == "utf-8-sig"
    assert list(res_tsv.df.columns) == ["col_a", "col_b"]


def test_excel_multisheet_support(tmp_path):
    xlsx_path = tmp_path / "workbook.xlsx"
    df_empty = pd.DataFrame()
    df_sales = pd.DataFrame({"order_id": [1, 2], "amount": [50.0, 75.0]})
    df_users = pd.DataFrame({"user_id": ["U1", "U2"], "name": ["Alice", "Bob"]})

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_empty.to_excel(writer, sheet_name="EmptySheet", index=False)
        df_sales.to_excel(writer, sheet_name="Sales", index=False)
        df_users.to_excel(writer, sheet_name="Users", index=False)

    # Default selects first non-empty sheet ("Sales")
    res_default = load_tabular_file(xlsx_path)
    assert res_default.available_sheets == ["EmptySheet", "Sales", "Users"]
    assert res_default.selected_sheet == "Sales"
    assert list(res_default.df.columns) == ["order_id", "amount"]

    # Explicit sheet selection ("Users")
    res_users = load_tabular_file(xlsx_path, sheet_name="Users")
    assert res_users.selected_sheet == "Users"
    assert list(res_users.df.columns) == ["user_id", "name"]

    # Invalid sheet raises 422
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(xlsx_path, sheet_name="NonExistent")
    assert exc_info.value.status_code == 422


def test_json_ndjson_and_malformed_validation(tmp_path):
    # Valid NDJSON
    ndjson_path = tmp_path / "events.json"
    ndjson_path.write_text('{"id": 1, "event": "click"}\n{"id": 2, "event": "buy"}\n', encoding="utf-8")
    res = load_tabular_file(ndjson_path)
    assert len(res.df) == 2

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(bad_json)
    assert exc_info.value.status_code == 422

    # Empty JSON array
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(empty_json)
    assert exc_info.value.status_code == 422


def test_corrupt_parquet_and_empty_file_validation(tmp_path):
    bad_pq = tmp_path / "corrupt.parquet"
    bad_pq.write_bytes(b"NOT_A_PARQUET_FILE")
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(bad_pq)
    assert exc_info.value.status_code == 422

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(empty_csv)
    assert exc_info.value.status_code == 422


def test_upload_limits_size_rows_and_columns(monkeypatch, tmp_path, client):
    # 1. File size limit -> 413
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0.0001")  # ~100 bytes
    big_csv = "a,b\n" + "1,2\n" * 50
    res = client.post("/upload", files={"file": ("big.csv", io.BytesIO(big_csv.encode()), "text/csv")})
    assert res.status_code == 413

    # 2. Row count limit -> 422
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setenv("MAX_UPLOAD_ROWS", "5")
    csv_path = tmp_path / "many_rows.csv"
    pd.DataFrame({"x": range(10)}).to_csv(csv_path, index=False)
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(csv_path, enforce_limits=True)
    assert exc_info.value.status_code == 422

    # 3. Column count limit -> 422
    monkeypatch.setenv("MAX_UPLOAD_ROWS", "1000")
    monkeypatch.setenv("MAX_UPLOAD_COLUMNS", "3")
    wide_path = tmp_path / "wide.csv"
    pd.DataFrame({"c1": [1], "c2": [2], "c3": [3], "c4": [4]}).to_csv(wide_path, index=False)
    with pytest.raises(IngestionError) as exc_info:
        load_tabular_file(wide_path, enforce_limits=True)
    assert exc_info.value.status_code == 422


def test_cleaning_audit_trail_raw_vs_clean_and_suggestions():
    raw_df = pd.DataFrame({
        "Order ID": [1, 2, 2, 3, 4],
        "Order Date": ["2024-01-01", "not_a_date", "not_a_date", "2024-01-03", "2024-01-04"],
        "Amount ": ["$100", "$200", "$200", "$-50", None],
        "EmptyCol": [None, None, None, None, None],
    })
    res = clean_dataset(
        raw_df,
        "messy_orders",
        options={
            "drop_invalid_dates": False,
            "drop_negative_values": False,
            "drop_missing_critical": False,
        },
    )
    rep = res.report

    assert "audit_trail" in rep and len(rep["audit_trail"]) >= 3
    steps = [entry["step"] for entry in rep["audit_trail"]]
    assert "drop_duplicates" in steps or "deduplicate_primary_key" in steps
    assert "column_name_sanitization" in steps
    assert rep["columns_after"] == 3
    assert "column_name_sanitization" in steps

    rvc = rep["raw_vs_clean"]
    assert rvc["rows_before"] == 5
    assert rvc["rows_after"] == 4
    assert rvc["duplicates_removed"] >= 1
    assert rvc["columns_dropped"] == 1
    assert rvc["raw_score"] < rvc["clean_score"]
    assert len(rep["suggestions"]) >= 1
    assert len(rep["issues"]) >= 1


def test_upload_preview_and_approve_preserves_raw_table(client):
    csv_data = "id,name,amount\n1,Alice,$100\n2,Bob,$200\n2,Bob,$200\n"
    prev_res = client.post(
        "/upload/preview",
        files={"file": ("orders_preview.csv", io.BytesIO(csv_data.encode()), "text/csv")},
    )
    assert prev_res.status_code == 200
    prev = prev_res.json()
    assert prev["table_name"] == "orders_preview"
    assert prev["raw_shape"] == [3, 3]
    assert prev["clean_shape"] == [2, 3]
    assert len(prev["raw_sample"]) == 3
    assert len(prev["clean_sample"]) == 2
    assert prev["cleaning"]["raw_vs_clean"]["duplicates_removed"] == 1

    # Approve and verify job completes + __raw table is untouched in DuckDB
    ap_res = client.post(f"/upload/approve/{prev['preview_id']}")
    assert ap_res.status_code == 202
    job = ap_res.json()
    status = client.get(job["status_url"]).json()
    assert status["status"] == "completed"
    result = client.get(job["result_url"]).json()
    assert result["table"] == "orders_preview"
    assert result["rows"] == 2
    assert result["cleaning"]["raw_vs_clean"]["rows_before"] == 3

    db_path = app.state.datapilot.duckdb_tool.database_path
    with duckdb.connect(db_path) as conn:
        raw_cnt = conn.execute('SELECT COUNT(*) FROM "orders_preview__raw"').fetchone()[0]
        clean_cnt = conn.execute('SELECT COUNT(*) FROM "orders_preview"').fetchone()[0]
        assert raw_cnt == 3
        assert clean_cnt == 2


def test_upload_preview_reject(client):
    csv_data = "id,val\n1,10\n"
    prev_res = client.post(
        "/upload/preview",
        files={"file": ("reject_me.csv", io.BytesIO(csv_data.encode()), "text/csv")},
    )
    assert prev_res.status_code == 200
    preview_id = prev_res.json()["preview_id"]

    rej_res = client.post(f"/upload/reject/{preview_id}")
    assert rej_res.status_code == 200
    assert client.post(f"/upload/approve/{preview_id}").status_code == 404


def test_large_dataset_upload(client):
    rows = 10_000
    df = pd.DataFrame({
        "id": range(rows),
        "category": ["A" if i % 2 == 0 else "B" for i in range(rows)],
        "amount": [float(i % 500) + 10.0 for i in range(rows)],
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    res = client.post("/upload", files={"file": ("large_10k.csv", buf, "text/csv")})
    assert res.status_code == 202
    job = res.json()
    assert client.get(job["status_url"]).json()["status"] == "completed"
    payload = client.get(job["result_url"]).json()
    assert payload["table"] == "large_10k"
    assert payload["rows"] == rows
    assert payload["report"]["profile"]["row_count"] == rows
