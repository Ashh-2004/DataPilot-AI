"""API key and admin authentication helpers + deployment security validation."""

from __future__ import annotations

import hmac
import logging
import os

from fastapi import Header, HTTPException

LOGGER = logging.getLogger(__name__)

_INSECURE_NEO4J_PASSWORDS = {"", "datapilot", "neo4j", "password", "test", "admin", "changeme", "123456"}
_INSECURE_API_KEYS = {"", "datapilot", "secret", "password", "test", "admin", "changeme", "123456", "api-key"}
_MIN_API_KEY_LENGTH = 16
_MIN_NEO4J_PASSWORD_LENGTH = 12


def _extract_token(x_api_key: str | None, authorization: str | None) -> str | None:
    """Extract an API token from X-API-Key or Authorization Bearer header."""
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _is_valid_api_token(token: str | None) -> bool:
    """Validate token against DATAPILOT_API_KEY (or DATAPILOT_ADMIN_KEY if configured)."""
    expected = os.getenv("DATAPILOT_API_KEY", "").strip()
    if not expected:
        return True
    if not token:
        return False
    if hmac.compare_digest(token, expected):
        return True
    admin_expected = os.getenv("DATAPILOT_ADMIN_KEY", "").strip()
    return bool(admin_expected) and hmac.compare_digest(token, admin_expected)


def require_api_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce API key authentication when DATAPILOT_API_KEY is configured."""
    expected = os.getenv("DATAPILOT_API_KEY", "").strip()
    if not expected:
        return
    token = _extract_token(x_api_key, authorization)
    if not _is_valid_api_token(token):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def require_admin_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce admin API key authentication for destructive operations."""
    expected = (os.getenv("DATAPILOT_ADMIN_KEY", "") or os.getenv("DATAPILOT_API_KEY", "")).strip()
    if not expected:
        return
    token = _extract_token(x_api_key, authorization)
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Admin privileges required.")


def validate_deployment_security() -> None:
    """Enforce API/admin key and Neo4j credential requirements in non-local environments."""
    env = os.getenv("DATAPILOT_ENV", "development").strip().lower()
    api_key = os.getenv("DATAPILOT_API_KEY", "").strip()
    admin_key = os.getenv("DATAPILOT_ADMIN_KEY", "").strip()
    neo4j_pw = os.getenv("NEO4J_PASSWORD", "datapilot").strip()

    if env in {"production", "prod", "staging"}:
        errors: list[str] = []
        if not api_key:
            errors.append("DATAPILOT_API_KEY must be set")
        elif len(api_key) < _MIN_API_KEY_LENGTH or api_key.lower() in _INSECURE_API_KEYS:
            errors.append(f"DATAPILOT_API_KEY is too weak (minimum {_MIN_API_KEY_LENGTH} non-predictable characters)")

        if not admin_key:
            errors.append("DATAPILOT_ADMIN_KEY must be set")
        elif len(admin_key) < _MIN_API_KEY_LENGTH or admin_key.lower() in _INSECURE_API_KEYS:
            errors.append(f"DATAPILOT_ADMIN_KEY is too weak (minimum {_MIN_API_KEY_LENGTH} non-predictable characters)")

        if api_key and admin_key and hmac.compare_digest(api_key, admin_key):
            errors.append("DATAPILOT_ADMIN_KEY must be distinct from DATAPILOT_API_KEY")

        if neo4j_pw.lower() in _INSECURE_NEO4J_PASSWORDS or len(neo4j_pw) < _MIN_NEO4J_PASSWORD_LENGTH:
            errors.append(
                f"NEO4J_PASSWORD must be changed from defaults and be at least {_MIN_NEO4J_PASSWORD_LENGTH} characters"
            )

        if errors:
            raise RuntimeError(
                f"Insecure deployment configuration for DATAPILOT_ENV={env!r}: " + "; ".join(errors)
            )
    else:
        if not api_key or not admin_key:
            LOGGER.warning("DATAPILOT_API_KEY / DATAPILOT_ADMIN_KEY not set (local development mode).")
        if neo4j_pw.lower() in _INSECURE_NEO4J_PASSWORDS:
            LOGGER.warning("NEO4J_PASSWORD is using a default value; override before non-local deployment.")
