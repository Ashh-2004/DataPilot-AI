"""Authenticated webhook routing with retry, backoff, and deduplication for n8n workflows."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from typing import Any

import requests
from dotenv import load_dotenv

LOGGER = logging.getLogger(__name__)


class AlertRouter:
    """Send authenticated, deduplicated notifications to configured n8n webhooks with retry."""

    def __init__(self) -> None:
        """Load webhook URL, auth secret, timeout, retry, and dedup settings from environment."""
        load_dotenv()
        self.webhook_url = os.getenv("N8N_WEBHOOK_URL", "").strip()
        self.reports_webhook_url = os.getenv("N8N_REPORTS_WEBHOOK_URL", "").strip()
        self.webhook_secret = os.getenv("N8N_WEBHOOK_SECRET", "").strip()
        self.timeout = float(os.getenv("N8N_WEBHOOK_TIMEOUT_SECONDS", "5"))
        self.max_retries = int(os.getenv("N8N_MAX_RETRIES", "3"))
        self.dedup_window_seconds = float(os.getenv("ALERT_DEDUP_WINDOW_SECONDS", "300"))
        self._recent_alerts: dict[str, float] = {}
        self._lock = threading.Lock()

    def _is_duplicate(self, dedup_key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            # Prune expired entries
            expired = [k for k, ts in self._recent_alerts.items() if now - ts >= self.dedup_window_seconds]
            for k in expired:
                self._recent_alerts.pop(k, None)
            if dedup_key in self._recent_alerts:
                return True
            self._recent_alerts[dedup_key] = now
            return False

    def send_payload(
        self,
        payload: dict[str, Any],
        notification_type: str = "anomaly_alert",
        dedup_key: str | None = None,
        webhook_url: str | None = None,
        count_failure: bool = True,
    ) -> dict[str, Any]:
        """Post a structured payload to n8n with authentication headers, deduplication, and retries."""
        target_url = (webhook_url or self.webhook_url or "").strip()
        if not target_url:
            return {"status": "skipped", "reason": "N8N_WEBHOOK_URL not configured", "attempts": 0}

        key_src = dedup_key or f"{notification_type}:{payload.get('table_name', '')}:{payload.get('title', '')}:{payload.get('query', '')}"
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
        if self._is_duplicate(digest):
            LOGGER.info("Suppressed duplicate n8n notification (%s)", notification_type)
            return {"status": "deduplicated", "attempts": 0, "dedup_key": digest}

        headers = {"Content-Type": "application/json"}
        if self.webhook_secret:
            headers["X-DataPilot-Webhook-Secret"] = self.webhook_secret
            headers["Authorization"] = f"Bearer {self.webhook_secret}"

        envelope = {
            "notification_type": notification_type,
            **payload,
        }

        last_err: str | None = None
        for attempt in range(1, max(1, self.max_retries) + 1):
            try:
                response = requests.post(target_url, json=envelope, headers=headers, timeout=self.timeout)
                response.raise_for_status()
                return {
                    "status": "delivered",
                    "attempts": attempt,
                    "status_code": response.status_code,
                    "notification_type": notification_type,
                }
            except requests.RequestException as exc:
                last_err = str(exc)
                LOGGER.warning("n8n webhook attempt %d/%d failed: %s", attempt, self.max_retries, exc)
                if attempt < self.max_retries:
                    time.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))

        if count_failure:
            try:
                from app.api.main import WORKFLOW_FAILURE_COUNT
                WORKFLOW_FAILURE_COUNT.inc()
            except Exception:
                pass
        return {
            "status": "failed",
            "attempts": max(1, self.max_retries),
            "error": last_err,
            "notification_type": notification_type,
        }

    def send(self, anomaly_result: dict[str, Any], query: str) -> dict[str, Any]:
        """Backward-compatible anomaly alert sender."""
        if not self.webhook_url:
            return {"status": "skipped", "attempts": 0}
        columns = anomaly_result.get("anomaly_columns", [])
        explanation = (
            f"Column {', '.join(str(column) for column in columns)} drove the anomaly."
            if columns
            else "No contributing columns were identified."
        )
        payload = {
            "query": query,
            "anomaly_count": int(anomaly_result.get("anomaly_count", 0)),
            "flagged_rows": anomaly_result.get("anomaly_rows", []),
            "explanation": explanation,
            "severity": anomaly_result.get("severity", "warning"),
        }
        return self.send_payload(payload, notification_type="anomaly_alert")
