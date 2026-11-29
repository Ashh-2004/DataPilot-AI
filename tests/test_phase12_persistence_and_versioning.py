"""Phase 3 tests: persistent upload jobs/previews across restarts, expiration, and concurrent/duplicate approval."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import time

from fastapi.testclient import TestClient

from app.api.main import UPLOAD_JOBS, UPLOAD_PREVIEWS, app
from app.services import upload_store


def test_upload_job_persists_across_api_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "persist_jobs.duckdb"))
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_bytes = b"id,amount\n1,10\n2,20\n"
    with TestClient(app) as client:
        up = client.post(
            "/upload",
            data={"table_name": "persist_tbl"},
            files={"file": ("persist_tbl.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert up.status_code == 202
        job_id = up.json()["job_id"]
        assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"

    # Simulate API restart by clearing in-memory registries and opening a fresh TestClient
    UPLOAD_JOBS.clear()
    UPLOAD_PREVIEWS.clear()

    with TestClient(app) as client2:
        status_res = client2.get(f"/jobs/{job_id}")
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "completed"

        result_res = client2.get(f"/jobs/{job_id}/result")
        assert result_res.status_code == 200
        assert result_res.json()["table"] == "persist_tbl"


def test_upload_preview_persists_across_restart_and_prevents_duplicate_or_concurrent_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "persist_previews.duckdb"))
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_bytes = b"id,amount\n1,100\n2,200\n"
    with TestClient(app) as client:
        prev = client.post(
            "/upload/preview",
            files={"file": ("prev_tbl.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert prev.status_code == 200
        preview_id = prev.json()["preview_id"]

    # Simulate API restart before approval
    UPLOAD_JOBS.clear()
    UPLOAD_PREVIEWS.clear()

    with TestClient(app) as client2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client2.post, f"/upload/approve/{preview_id}")
            f2 = pool.submit(client2.post, f"/upload/approve/{preview_id}")
            r1 = f1.result()
            r2 = f2.result()

        statuses = sorted([r1.status_code, r2.status_code])
        assert statuses == [202, 409]

        winner = r1 if r1.status_code == 202 else r2
        job_id = winner.json()["job_id"]
        assert client2.get(f"/jobs/{job_id}").json()["status"] == "completed"

        # Subsequent duplicate approval or reject also returns 409
        assert client2.post(f"/upload/approve/{preview_id}").status_code == 409
        assert client2.post(f"/upload/reject/{preview_id}").status_code == 409


def test_expired_upload_preview_returns_410(tmp_path, monkeypatch):
    db_path = str(tmp_path / "expired_preview.duckdb")
    monkeypatch.setenv("DUCKDB_PATH", db_path)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    csv_bytes = b"id,amount\n1,10\n"
    with TestClient(app) as client:
        prev = client.post(
            "/upload/preview",
            files={"file": ("exp_tbl.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert prev.status_code == 200
        preview_id = prev.json()["preview_id"]

        # Force expiration in DuckDB
        import duckdb
        with duckdb.connect(db_path) as conn:
            conn.execute(
                "UPDATE _upload_previews SET expires_at = ? WHERE preview_id = ?",
                [time.time() - 10.0, preview_id],
            )
        UPLOAD_PREVIEWS.clear()

        res = client.post(f"/upload/approve/{preview_id}")
        assert res.status_code == 410
        assert upload_store.claim_preview(db_path, preview_id, "approved")[0] == "expired"
