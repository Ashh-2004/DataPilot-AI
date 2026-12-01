"""Short-lived, single-use WebSocket session token store (60s TTL)."""

from __future__ import annotations

import secrets
import threading
import time

DEFAULT_WS_TOKEN_TTL_SECONDS = 60.0

_LOCK = threading.Lock()
_TOKENS: dict[str, float] = {}


def issue_ws_token(ttl_seconds: float = DEFAULT_WS_TOKEN_TTL_SECONDS) -> str:
    """Issue a cryptographically random, single-use WebSocket token with a short TTL."""
    now = time.monotonic()
    token = secrets.token_urlsafe(32)
    with _LOCK:
        # Prune expired tokens opportunistically
        expired = [k for k, exp in _TOKENS.items() if exp <= now]
        for k in expired:
            _TOKENS.pop(k, None)
        _TOKENS[token] = now + max(0.001, float(ttl_seconds))
    return token


def consume_ws_token(token: str | None) -> bool:
    """Validate and consume a single-use WebSocket token. Returns True if valid and unexpired."""
    if not token:
        return False
    now = time.monotonic()
    with _LOCK:
        expires_at = _TOKENS.pop(token.strip(), None)
    if expires_at is None:
        return False
    return expires_at > now


def clear_ws_tokens() -> None:
    """Clear all issued WebSocket tokens (for tests)."""
    with _LOCK:
        _TOKENS.clear()
