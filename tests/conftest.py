"""Pytest configuration and environment isolation for DataPilot AI tests.

Prevents host `.env` production credentials and settings from leaking into
unit/integration tests via `python-dotenv`'s `load_dotenv()`, while allowing
individual tests to opt into production mode or custom keys via `monkeypatch`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="datapilot_pytest_"))

_TEST_ENV_DEFAULTS: dict[str, str] = {
    "DATAPILOT_ENV": "development",
    "DATAPILOT_API_KEY": "",
    "DATAPILOT_ADMIN_KEY": "",
    "NEO4J_PASSWORD": "datapilot",
    "N8N_WEBHOOK_URL": "",
    "DUCKDB_PATH": str(_TEST_ROOT / "datapilot_session.duckdb"),
    "DATAPILOT_DISABLE_RATE_LIMIT": "1",
}


def _apply_test_env_defaults() -> None:
    """Seed isolated test defaults before application modules call load_dotenv()."""
    for key, value in _TEST_ENV_DEFAULTS.items():
        os.environ[key] = value


# Apply at conftest load time (before test modules import app.api.main).
_apply_test_env_defaults()


@pytest.fixture(autouse=True)
def isolate_test_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Isolate every test from `.env` leakage and `./data/datapilot.duckdb` file-lock contention."""
    for key, value in _TEST_ENV_DEFAULTS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "test_datapilot.duckdb"))

    # Prevent lazy load_dotenv() calls (e.g. AlertRouter, AnomalyDetector) from
    # re-injecting `.env` values if a test deletes an env var with monkeypatch.delenv.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    for mod_name in ("app.ml.alert_router", "app.ml.anomaly_detector", "app.api.main"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "load_dotenv"):
            monkeypatch.setattr(mod, "load_dotenv", lambda *args, **kwargs: False)

    # Redirect upload job/preview directories to tmp_path so tests never write to ./data/
    main_mod = sys.modules.get("app.api.main")
    if main_mod is not None:
        if hasattr(main_mod, "UPLOAD_JOB_DIR"):
            monkeypatch.setattr(main_mod, "UPLOAD_JOB_DIR", tmp_path / "upload_jobs")
        if hasattr(main_mod, "UPLOAD_PREVIEW_DIR"):
            monkeypatch.setattr(main_mod, "UPLOAD_PREVIEW_DIR", tmp_path / "upload_previews")

    yield
