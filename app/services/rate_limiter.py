"""Thread-safe sliding-window rate limiter for compute-heavy API endpoints."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, limit_per_minute: int = 60, window_seconds: int = 60) -> None:
        self.limit_per_minute = max(1, int(limit_per_minute))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str, limit: int | None = None) -> tuple[bool, int]:
        """Record a hit for client_key if under limit; return (allowed, retry_after_seconds)."""
        cap = max(1, int(limit if limit is not None else self.limit_per_minute))
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            q = self._hits[client_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= cap:
                oldest = q[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest)) + 1)
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded hits (useful in tests)."""
        with self._lock:
            self._hits.clear()


_DEFAULT_LIMITER = SlidingWindowRateLimiter(
    limit_per_minute=int(os.getenv("DATAPILOT_RATE_LIMIT_PER_MIN", "60") or "60"),
)


def _get_client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing per-client sliding-window rate limits."""
    disabled = os.getenv("DATAPILOT_DISABLE_RATE_LIMIT", "").strip().lower()
    if disabled in {"1", "true", "yes"}:
        return

    limit_env = os.getenv("DATAPILOT_RATE_LIMIT_PER_MIN", "").strip()
    limit = int(limit_env) if limit_env.isdigit() and int(limit_env) > 0 else _DEFAULT_LIMITER.limit_per_minute
    client_key = _get_client_key(request)
    allowed, retry_after = _DEFAULT_LIMITER.check(client_key, limit=limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )
