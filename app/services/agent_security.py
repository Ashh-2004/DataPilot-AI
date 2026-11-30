"""Security helpers for AI agents: prompt sanitization, untrusted data framing, output bounding, and error redaction."""

from __future__ import annotations

import json
import re
from typing import Any

MAX_QUESTION_CHARS = 2000
MAX_MODEL_RESPONSE_CHARS = 16000
MAX_CELL_CHARS = 200
MAX_UNTRUSTED_DATA_CHARS = 2500

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SENSITIVE_URL_KEY_RE = re.compile(r"([?&](?:key|api_key|token|secret|password)=)[^&\s]+", re.IGNORECASE)
_URI_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s]+:)[^@\s]+(@)")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_FILE_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s'\";]+|/(?:app|tmp|var|etc|home|Users)/[^\s'\";]+)")


def sanitize_prompt_input(text: str, max_chars: int = MAX_QUESTION_CHARS) -> str:
    """Strip control characters and bound length of user-provided prompt text."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", str(text))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned


def sanitize_untrusted_data(
    data: Any,
    max_cell_chars: int = MAX_CELL_CHARS,
    max_rows: int = 5,
    max_total_chars: int = MAX_UNTRUSTED_DATA_CHARS,
) -> str:
    """Safely serialize untrusted dataset samples/rows for LLM prompts with strict bounds and XML framing."""
    def _clean_val(val: Any) -> Any:
        if isinstance(val, str):
            s = _CONTROL_CHARS_RE.sub("", val).replace("\r", " ").replace("\n", " ")
            s = re.sub(r"</?\s*untrusted_data\s*>", "[TAG]", s, flags=re.IGNORECASE)
            if len(s) > max_cell_chars:
                s = s[:max_cell_chars] + "..."
            return s
        if isinstance(val, dict):
            return {str(k)[:80]: _clean_val(v) for k, v in list(val.items())[:30]}
        if isinstance(val, list):
            return [_clean_val(v) for v in val[:max_rows]]
        return val

    safe_obj = _clean_val(data)
    serialized = json.dumps(safe_obj, default=str, ensure_ascii=False)
    if len(serialized) > max_total_chars:
        serialized = serialized[:max_total_chars] + "...]"
    return f"<untrusted_data>\n{serialized}\n</untrusted_data>"


def truncate_model_output(text: str, max_chars: int = MAX_MODEL_RESPONSE_CHARS) -> str:
    """Bound raw LLM output length to prevent oversized response parsing/memory exhaustion."""
    if not text:
        return ""
    s = str(text)
    if len(s) > max_chars:
        return s[:max_chars]
    return s


def redact_sensitive_error(err: str, max_chars: int = 500) -> str:
    """Redact API keys, URI credentials, bearer tokens, and local filesystem paths from error strings."""
    if not err:
        return ""
    cleaned = _SENSITIVE_URL_KEY_RE.sub(r"\1[REDACTED]", str(err))
    cleaned = _URI_CREDS_RE.sub(r"\1[REDACTED]\2", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _FILE_PATH_RE.sub("[PATH]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "..."
    return cleaned
