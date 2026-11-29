"""Phase 4 regression & stability tests: interrupted-job recovery, failed background jobs, atomic inserts, duplicate uploads, and concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import time

import duckdb
from fastapi.testclient import TestClient

from app.api.main import UPLOAD_JOBS, app
from app.services import upload_store


def test_interrupted_upload_jobs_marked_failed_on_startup(tmp_path, monkeypatch):
    db_path = str(tmp_path / "interrupted_jobs.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    upload_store.create_job(
        db_path,
        {
            "job_id": "stale-running-job",
            "status": "running",
            "stage": "processing",
            "total_files": 1,
            "completed_files": 0,
            "created_at": time.time() - 60,
        },
    )
    UPLOAD_JOBS.clear()

    with TestClient(app) as client:
        res = client.get("/jobs/stale-running-job")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "failed"
        assert "Interrupted by server restart" in body["error"]


def test_background_upload_failure_persists_failed_status(tmp_path, monkeypatch):
    db_path = str(tmp_path / "failed_job.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    # Valid extension (.csv) but corrupt/unparseable empty-header content or forced ingestion failure
    with TestClient(app) as client:
        up = client.post(
            "/upload",
            files={"file": ("broken.csv", io.BytesIO(b"\x00\x00\x00\x00"), "text/csv")},
        )
        assert up.status_code == 202
        job_id = up.json()["job_id"]
        status_res = client.get(f"/jobs/{job_id}")
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "failed"
        assert status_res.json().get("error")

    UPLOAD_JOBS.clear()
    with TestClient(app) as client2:
        persisted = client2.get(f"/jobs/{job_id}")
        assert persisted.status_code == 200
        assert persisted.json()["status"] == "failed"


def test_append_records_no_partial_insert_on_type_mismatch(tmp_path, monkeypatch):
    db_path = str(tmp_path / "no_partial.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_data = "order_id,amount\n1,10.0\n2,20.0\n"
    with TestClient(app) as client:
        up = client.post(
            "/upload",
            data={"table_name": "atomic_orders"},
            files={"file": ("atomic_orders.csv", io.BytesIO(csv_data.encode()), "text/csv")},
        )
        assert up.status_code == 202
        assert client.get(f"/jobs/{up.json()['job_id']}").json()["status"] == "completed"

        # Batch contains 1 valid row and 1 type-incompatible row ('not_a_number' for DOUBLE)
        bad_res = client.post(
            "/datasets/atomic_orders/records",
            json={
                "records": [
                    {"order_id": 3, "amount": 30.0},
                    {"order_id": 4, "amount": "not_a_number"},
                ]
            },
        )
        assert bad_res.status_code == 422

        with duckdb.connect(db_path) as conn:
            count = conn.execute('SELECT COUNT(*) FROM "atomic_orders"').fetchone()[0]
        assert count == 2


def test_duplicate_filename_uploads_create_distinct_tables(tmp_path, monkeypatch):
    db_path = str(tmp_path / "dup_uploads.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_data = b"id,val\n1,10\n2,20\n"
    with TestClient(app) as client:
        r1 = client.post("/upload", files={"file": ("dup_sales.csv", io.BytesIO(csv_data), "text/csv")})
        assert r1.status_code == 202
        res1 = client.get(f"/jobs/{r1.json()['job_id']}/result").json()

        r2 = client.post("/upload", files={"file": ("dup_sales.csv", io.BytesIO(csv_data), "text/csv")})
        assert r2.status_code == 202
        res2 = client.get(f"/jobs/{r2.json()['job_id']}/result").json()

        assert res1["table"] == "dup_sales"
        assert res2["table"] == "dup_sales_2"


def test_concurrent_api_reads_and_drilldown(tmp_path, monkeypatch):
    db_path = str(tmp_path / "concurrent_reads.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_data = "region,revenue\nNorth,100\nSouth,200\nEast,150\nWest,250\n"
    with TestClient(app) as client:
        up = client.post(
            "/upload",
            data={"table_name": "conc_sales"},
            files={"file": ("conc_sales.csv", io.BytesIO(csv_data.encode()), "text/csv")},
        )
        assert up.status_code == 202
        assert client.get(f"/jobs/{up.json()['job_id']}").json()["status"] == "completed"

        def _hit_api(i: int) -> tuple[int, int, int]:
            h = client.get("/health").status_code
            d = client.get("/datasets").status_code
            dd = client.post(
                "/query/drilldown",
                json={"table_name": "conc_sales", "group_by": "region", "metric_col": "revenue"},
            ).status_code
            return h, d, dd

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_hit_api, range(12)))

        assert all(r == (200, 200, 200) for r in results)
