"""Regression tests ensuring `.env` settings do not leak into pytest runs."""

from __future__ import annotations

import os

import pytest

from app.api.main import validate_deployment_security
from app.ml.alert_router import AlertRouter
from app.ml.anomaly_detector import AnomalyDetector


def test_default_test_environment_is_isolated_from_dotenv():
    """Tests should start in development mode with empty API keys regardless of `.env`."""
    assert os.getenv("DATAPILOT_ENV") == "development"
    assert os.getenv("DATAPILOT_API_KEY") == ""
    assert os.getenv("DATAPILOT_ADMIN_KEY") == ""
    assert os.getenv("NEO4J_PASSWORD") == "datapilot"
    assert os.getenv("N8N_WEBHOOK_URL") == ""


def test_lazy_load_dotenv_calls_do_not_reinject_secrets(monkeypatch: pytest.MonkeyPatch):
    """Instantiating AlertRouter or AnomalyDetector must not re-populate deleted env vars from `.env`."""
    monkeypatch.delenv("DATAPILOT_ENV", raising=False)
    monkeypatch.delenv("DATAPILOT_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_ADMIN_KEY", raising=False)

    AlertRouter()
    AnomalyDetector()

    assert os.getenv("DATAPILOT_ENV") is None
    assert os.getenv("DATAPILOT_API_KEY") is None
    assert os.getenv("DATAPILOT_ADMIN_KEY") is None


def test_production_security_checks_remain_enforced_when_opted_in(monkeypatch: pytest.MonkeyPatch):
    """Test isolation must not weaken production deployment security validation."""
    monkeypatch.setenv("DATAPILOT_ENV", "production")
    with pytest.raises(RuntimeError, match="DATAPILOT_API_KEY"):
        validate_deployment_security()


def test_environment_mutations_do_not_leak_across_tests():
    """Confirm previous test's production opt-in did not persist."""
    assert os.getenv("DATAPILOT_ENV") == "development"
    assert os.getenv("DATAPILOT_API_KEY") == ""
