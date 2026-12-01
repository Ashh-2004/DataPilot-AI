"""Phase 24 targeted tests: browser WebSocket URL resolution and Docker Compose frontend env."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


def _load_ws_helper():
    src = Path("app/frontend/streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_browser_ws_url"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, Any] = {
        "os": __import__("os"),
        "urlparse": urlparse,
        "API_URL": "http://api:8000",
    }
    exec(compile(mod, filename="ws_helper.py", mode="exec"), ns)
    return ns["build_browser_ws_url"], src


def test_docker_compose_preserves_internal_api_url_and_sets_public_api_url():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    fe = compose["services"]["frontend"]
    assert fe["build"]["target"] == "frontend"
    nginx_conf = Path("infra/nginx.conf").read_text(encoding="utf-8")
    assert "http://api:8000/" in nginx_conf
    assert "http://api:8000/ws/" in nginx_conf


def test_build_browser_ws_url_http_https_and_invalid_fallbacks():
    build_ws, src = _load_ws_helper()

    # HTTP -> WS, HTTPS -> WSS
    assert build_ws("http://localhost:8000", "http://api:8000") == "ws://localhost:8000/ws/events"
    assert build_ws("https://data.example.com", "http://api:8000") == "wss://data.example.com/ws/events"
    assert build_ws("https://data.example.com/proxy/", "http://api:8000") == "wss://data.example.com/proxy/ws/events"

    # Missing or malformed PUBLIC_API_URL must NEVER fall back to internal Docker 'api' hostname
    assert build_ws("", "http://api:8000") is None
    assert build_ws("not-a-url", "http://api:8000") is None
    assert build_ws("ftp://localhost:8000", "http://api:8000") is None
    assert build_ws("http://api:8000", "http://api:8000") is None

    # Local non-Docker dev (API_URL=http://localhost:8000) still works when PUBLIC_API_URL is unset
    assert build_ws("", "http://localhost:8000") == "ws://localhost:8000/ws/events"

    # Auth-enabled fallback remains intact and no API key is injected into browser JS
    assert 'if os.getenv("DATAPILOT_API_KEY", "").strip():' in src
    ws_section = src[src.index("if os.getenv(\"DATAPILOT_API_KEY\"") : src.index("ev_c1, ev_c2")]
    assert "DATAPILOT_API_KEY" in ws_section.splitlines()[0]
    assert "X-API-Key" not in ws_section
    assert "api_key=" not in ws_section
