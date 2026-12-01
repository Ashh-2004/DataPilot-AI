"""ChatGPT / Gemini-Style AI Data Scientist Client for DataPilot AI."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import openpyxl
import pandas as pd
import plotly.express as px
import pyarrow
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
MAX_CHAT_MESSAGES = max(1, int(os.getenv("DATAPILOT_MAX_CHAT_MESSAGES", "40")))
MAX_CHAT_DATAFRAMES = max(1, int(os.getenv("DATAPILOT_MAX_CHAT_DATAFRAMES", "10")))


def _prune_chat_messages(
    messages: list[dict[str, Any]],
    max_messages: int = MAX_CHAT_MESSAGES,
    max_dataframes: int = MAX_CHAT_DATAFRAMES,
) -> list[dict[str, Any]]:
    """Bound chat history length and DataFrame retention while preserving text, SQL, and context."""
    trimmed = list(messages[-max_messages:]) if max_messages > 0 else []
    kept_dfs = 0
    for msg in reversed(trimmed):
        df = msg.get("data_frame")
        if df is not None:
            if kept_dfs < max_dataframes:
                kept_dfs += 1
            else:
                msg.pop("data_frame", None)
                msg.pop("chart", None)
    return trimmed


def _clear_workspace_session_state(state: Any) -> None:
    """Clear workspace-specific session state after a successful /reset while preserving user preferences."""
    state["messages"] = []
    state["last_upload"] = None
    state["pending_preview"] = None
    state["dash_drill_filters"] = {}
    state.pop("dash_active_table", None)
    state.pop("report_question_submitted", None)

    exact_keys = (
        "sql_explorer_query",
        "sql_explorer_input",
        "sql_explorer_result",
        "sql_explorer_error",
        "sql_explorer_last_default",
        "sql_explorer_last_prog",
        "sql_show_schemas",
        "history_search_input",
        "dash_table_select",
        "dash_metric_select",
        "ml_table_select",
        "run_sched_select",
    )
    for k in exact_keys:
        state.pop(k, None)

    prefixes = (
        "ml_res_",
        "generated_report_",
        "report_html_",
        "ver_cmp_res_",
        "ver_from_",
        "ver_to_",
        "append_records_input_",
        "show_export_",
        "chat_csv_",
        "chat_chart_",
    )
    for k in list(state.keys()):
        if isinstance(k, str) and k.startswith(prefixes):
            state.pop(k, None)


def build_browser_ws_url(public_api_url: str | None = None, internal_api_url: str | None = None) -> str | None:
    """Construct a browser-safe WebSocket URL from PUBLIC_API_URL without falling back to Docker internal hosts."""
    raw = (public_api_url if public_api_url is not None else os.getenv("PUBLIC_API_URL", "")).strip()
    if not raw:
        fallback = (internal_api_url if internal_api_url is not None else os.getenv("API_URL", API_URL)).strip()
        parsed_fb = urlparse(fallback)
        if parsed_fb.scheme.lower() in {"http", "https"} and parsed_fb.hostname in {"localhost", "127.0.0.1", "::1"}:
            raw = fallback
        else:
            return None

    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        return None
    if parsed.hostname.lower() == "api":
        return None

    ws_scheme = "wss" if scheme == "https" else "ws"
    base_path = parsed.path.rstrip("/")
    return f"{ws_scheme}://{parsed.netloc}{base_path}/ws/events"


_UNSAFE_ERROR_RE = re.compile(
    r"(?i)("
    r"traceback|stack\s*trace|file\s+\"|\bline\s+\d+\b|"
    r"[a-z]:\\|/(?:app|home|usr|var|etc|tmp|users)/|"
    r"bearer\s+[a-z0-9._-]+|x-api-key|api[_-]?key|password|secret|token|"
    r"(?:bolt|redis|postgres(?:ql)?|mysql)://|sk-[a-z0-9]{8,}|"
    r"\b(?:select|insert|update|delete|drop|alter|create|from|where|join|duckdb|sqlite|psycopg|sqlalchemy|sqlglot)\b"
    r")"
)


def _extract_response_error(resp: Any) -> str:
    """Return a sanitized, status-aware error message without exposing internal or secret details."""
    status_code = getattr(resp, "status_code", None)
    code_label = f"HTTP {status_code}" if isinstance(status_code, int) else "Request failed"

    if isinstance(status_code, int) and status_code >= 500:
        return f"{code_label}: Server error while processing the request. Please try again."
    if status_code == 401:
        return "HTTP 401: Authentication required or invalid credentials."
    if status_code == 403:
        return "HTTP 403: Permission denied for this operation."
    if status_code == 404:
        return "HTTP 404: Requested resource was not found."

    try:
        headers = getattr(resp, "headers", None)
        ct = headers.get("content-type", "") if hasattr(headers, "get") else ""
        if "application/json" in str(ct).lower():
            data = resp.json()
            if isinstance(data, dict):
                detail = data.get("detail") or data.get("message") or data.get("error")
                if isinstance(detail, str):
                    clean = " ".join(detail.strip().splitlines())
                    if clean and len(clean) <= 240 and not _UNSAFE_ERROR_RE.search(clean):
                        return f"{code_label}: {clean}"
    except Exception:
        pass

    if status_code in (400, 422):
        return f"{code_label}: Request validation failed."
    return f"{code_label}: Request could not be processed."


def _sync_sql_explorer_state(
    state: Any,
    sql_datasets: list[str],
    default_sql: str,
) -> None:
    """Keep sql_explorer_input synchronized with programmatic updates and default table switches."""
    last_default = state.get("sql_explorer_last_default")
    current_input = state.get("sql_explorer_input")
    prog_query = state.get("sql_explorer_query")
    last_prog = state.get("sql_explorer_last_prog")

    if prog_query and prog_query != last_prog:
        state["sql_explorer_input"] = prog_query
        state["sql_explorer_last_prog"] = prog_query
    elif current_input is None or (
        last_default is not None
        and current_input == last_default
        and default_sql != last_default
    ):
        state["sql_explorer_input"] = default_sql
        state["sql_explorer_query"] = default_sql
        state["sql_explorer_last_prog"] = default_sql

    state["sql_explorer_last_default"] = default_sql


def _safe_nonneg_int(value: Any, default: int = 0) -> int:
    """Parse a non-negative integer safely, falling back to default on null/bool/malformed input."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _poll_upload_job(
    job_id: str,
    total_files: int = 1,
    *,
    max_polls: int = 600,
    poll_interval: float = 1.0,
) -> dict[str, Any]:
    """Poll an upload job with bounded progress updates, malformed-payload guards, and timeout handling."""
    progress = st.progress(0.0, text="Upload queued...")
    total_hint = max(_safe_nonneg_int(total_files, 1), 1)
    for _ in range(max_polls):
        status_response = api_request("GET", f"/jobs/{job_id}", timeout=10)
        status_response.raise_for_status()
        status = status_response.json()
        if not isinstance(status, dict):
            raise RuntimeError(f"Upload job {job_id} returned a malformed status payload.")

        completed_files = _safe_nonneg_int(status.get("completed_files"), 0)
        denom = _safe_nonneg_int(status.get("total_files"), total_hint)
        if denom <= 0:
            denom = total_hint
        ratio = max(0.0, min(completed_files / denom, 0.99))
        stage = str(status.get("stage") or "Processing")
        progress.progress(ratio, text=f"{stage} ({completed_files}/{denom} files)")

        job_status = str(status.get("status") or "").strip().lower()
        if job_status == "completed":
            result_response = api_request("GET", f"/jobs/{job_id}/result", timeout=30)
            result_response.raise_for_status()
            result_payload = result_response.json()
            if not isinstance(result_payload, dict):
                raise RuntimeError(f"Upload job {job_id} returned a malformed result payload.")
            progress.progress(1.0, text="Analysis completed")
            return result_payload
        if job_status == "failed":
            raise RuntimeError(status.get("error") or "Background upload analysis failed.")
        if job_status in {"cancelled", "canceled"}:
            raise RuntimeError(f"Upload job {job_id} was cancelled.")
        if job_status not in {"queued", "pending", "running", "processing"}:
            raise RuntimeError(
                status.get("error")
                or f"Upload job {job_id} terminated with unexpected status '{job_status or 'missing'}'."
            )
        if poll_interval > 0:
            time.sleep(poll_interval)
    raise TimeoutError(
        f"Upload job {job_id} timed out after {max_polls} polls. Check the Live Activity Feed for background status."
    )


def get_api_headers(admin: bool = False) -> dict[str, str]:
    """Build authentication headers for DataPilot backend API requests without exposing secrets to the browser."""
    headers: dict[str, str] = {}
    api_key = os.getenv("DATAPILOT_API_KEY", "").strip()
    admin_key = os.getenv("DATAPILOT_ADMIN_KEY", "").strip()
    if admin and admin_key:
        headers["X-API-Key"] = admin_key
    elif api_key:
        headers["X-API-Key"] = api_key
    elif admin and api_key:
        headers["X-API-Key"] = api_key
    return headers


def api_request(method: str, path: str, *, admin: bool = False, **kwargs: Any) -> requests.Response:
    """Centralized API request helper that injects DataPilot auth headers."""
    headers = dict(kwargs.pop("headers", None) or {})
    for key, val in get_api_headers(admin=admin).items():
        headers.setdefault(key, val)
    url = f"{API_URL}{path}" if path.startswith("/") else f"{API_URL}/{path}"
    return requests.request(method=method.upper(), url=url, headers=headers, **kwargs)


class _UncachedHttpError(RuntimeError):
    """Raised inside @st.cache_data helpers so HTTP errors are never cached."""


def _auth_cache_key(admin: bool = False) -> str:
    """Return the active credential string for cache isolation across auth contexts."""
    headers = get_api_headers(admin=admin)
    return headers.get("X-API-Key", "")


@st.cache_data(ttl=5, show_spinner=False)
def _fetch_datasets_cached(api_url: str, api_key: str) -> list[dict[str, Any]]:
    """Cache /datasets across tabs within a short TTL to avoid duplicate calls per rerun."""
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.get(f"{api_url}/datasets", headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


def get_datasets_list() -> list[dict[str, Any]]:
    """Return cached dataset summaries using current server-side API credentials."""
    try:
        return _fetch_datasets_cached(API_URL, _auth_cache_key())
    except _UncachedHttpError:
        return []


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_dataset_report_cached(api_url: str, api_key: str, table_name: str) -> dict[str, Any]:
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.get(f"{api_url}/datasets/{table_name}/report", headers=headers, timeout=15)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_dataset_versions_cached(api_url: str, api_key: str, table_name: str) -> list[dict[str, Any]]:
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.get(f"{api_url}/datasets/{table_name}/versions", headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_dataset_comparisons_cached(api_url: str, api_key: str, table_name: str, limit: int = 10) -> list[dict[str, Any]]:
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.get(f"{api_url}/datasets/{table_name}/comparisons", params={"limit": limit}, headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_relationships_cached(api_url: str, api_key: str) -> list[dict[str, Any]]:
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.get(f"{api_url}/relationships", headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_history_cached(api_url: str, api_key: str, endpoint: str, query: str, limit: int = 50) -> list[dict[str, Any]]:
    headers = {"X-API-Key": api_key} if api_key else {}
    params: dict[str, Any] = {"q": query, "limit": limit} if query else {"limit": limit}
    resp = requests.get(f"{api_url}{endpoint}", params=params, headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_automation_cached(api_url: str, api_key: str, path: str, limit: int | None = None) -> list[dict[str, Any]]:
    headers = {"X-API-Key": api_key} if api_key else {}
    params = {"limit": limit} if limit is not None else None
    resp = requests.get(f"{api_url}{path}", params=params, headers=headers, timeout=10)
    if not resp.ok:
        raise _UncachedHttpError(_extract_response_error(resp))
    return resp.json()


def _invalidate_frontend_caches(scope: str = "all") -> None:
    """Invalidate targeted read-only frontend caches after successful mutations."""
    if scope in {"all", "datasets"}:
        _fetch_datasets_cached.clear()
        _fetch_dataset_report_cached.clear()
        _fetch_dataset_versions_cached.clear()
        _fetch_dataset_comparisons_cached.clear()
    if scope in {"all", "relationships"}:
        _fetch_relationships_cached.clear()
    if scope in {"all", "history"}:
        _fetch_history_cached.clear()
    if scope in {"all", "automation"}:
        _fetch_automation_cached.clear()

st.set_page_config(
    page_title="DataPilot AI | Conversational Data Scientist",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for ChatGPT/Gemini style aesthetics (theme-aware for Light & Dark modes)
st.markdown(
    """
    <style>
    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
    }
    .chat-card {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
    }
    .metric-badge {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 8px 12px;
        display: inline-block;
        margin-right: 8px;
    }
    .issue-card-high {
        background-color: rgba(239, 68, 68, 0.12);
        color: var(--text-color);
        border-left: 4px solid #ef4444;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .issue-card-medium {
        background-color: rgba(245, 158, 11, 0.12);
        color: var(--text-color);
        border-left: 4px solid #f59e0b;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .issue-card-low {
        background-color: rgba(59, 130, 246, 0.12);
        color: var(--text-color);
        border-left: 4px solid #3b82f6;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_upload" not in st.session_state:
    st.session_state.last_upload = None
if "pending_preview" not in st.session_state:
    st.session_state.pending_preview = None


def load_uploaded_dataframe(file: Any, filename: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Load DataFrame from file path or file-like object using unified ingestion validation."""
    import tempfile
    from app.services.ingestion import load_tabular_file

    if isinstance(file, (str, Path)):
        return load_tabular_file(file, filename=filename, sheet_name=sheet_name, enforce_limits=False).df

    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        data = file.read() if hasattr(file, "read") else bytes(file)
        tmp.write(data)
    try:
        return load_tabular_file(tmp_path, filename=filename, sheet_name=sheet_name, enforce_limits=False).df
    finally:
        tmp_path.unlink(missing_ok=True)


def render_safe_table(df: pd.DataFrame, max_rows: int = 500) -> None:
    """Render dataframe safely with a display row cap without mutating the underlying DataFrame."""
    if df.empty:
        return
    total_rows = len(df)
    display_df = df.iloc[:max_rows] if max_rows > 0 and total_rows > max_rows else df
    if max_rows > 0 and total_rows > max_rows:
        st.caption(f"Showing first {max_rows:,} of {total_rows:,} rows. Use Export CSV for complete data.")
    try:
        st.dataframe(display_df, use_container_width=True)
    except Exception:
        st.table(display_df.head(25))


def _build_chat_csv_export(df: pd.DataFrame) -> str:
    """Serialize complete DataFrame to CSV only when requested for export."""
    return df.to_csv(index=False)


def _build_chat_chart_html(fig: Any) -> str:
    """Serialize Plotly figure to standalone HTML only when requested for export."""
    return fig.to_html(full_html=True, include_plotlyjs="cdn")


def render_plotly_chart(chart: Any, df_override: pd.DataFrame | None = None, key: str | None = None, on_select: str | None = None) -> Any:
    """Render Plotly chart based on ChartSpec dictionary or dataclass and return the figure."""
    if isinstance(chart, dict):
        chart_type = chart.get("chart_type") or chart.get("type")
        title = chart.get("title", "")
        x = chart.get("x")
        y = chart.get("y")
        color = chart.get("color")
        data_records = chart.get("data", [])
        df = df_override if df_override is not None else (pd.DataFrame(data_records) if data_records else pd.DataFrame())
    else:
        chart_type = getattr(chart, "chart_type", None) or getattr(chart, "type", None)
        title = getattr(chart, "title", "")
        x = getattr(chart, "x", None)
        y = getattr(chart, "y", None)
        color = getattr(chart, "color", None)
        data = getattr(chart, "data", None)
        df = df_override if df_override is not None else (data if isinstance(data, pd.DataFrame) else pd.DataFrame())

    if df.empty:
        return None

    try:
        if chart_type == "line":
            fig = px.line(df, x=x, y=y, color=color, title=title)
        elif chart_type == "bar":
            fig = px.bar(df, x=x, y=y, color=color, title=title)
        elif chart_type == "histogram":
            fig = px.histogram(df, x=x, color=color, title=title)
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x, y=y, color=color, title=title)
        elif chart_type == "heatmap":
            fig = px.imshow(df.set_index(x) if x in df.columns else df, title=title)
        elif chart_type == "box":
            fig = px.box(df, x=x, y=y, color=color, title=title)
        elif chart_type == "pie":
            fig = px.pie(df, names=x, values=y, title=title)
        elif chart_type == "area":
            fig = px.area(df, x=x, y=y, color=color, title=title)
        else:
            fig = px.bar(df, x=x, y=y, title=title)

        kwargs: dict[str, Any] = {"use_container_width": True}
        if key:
            kwargs["key"] = key
        if on_select:
            kwargs["on_select"] = on_select
        st.plotly_chart(fig, **kwargs)
        return fig
    except Exception as exc:
        st.caption(f"Chart render warning: {exc}")
        return None


def render_dataset_health(report: dict[str, Any]) -> None:
    """Display the Dataset Health section above the report."""
    health = report.get("quality_health") or report.get("profile", {}).get("quality_health")
    if not health:
        if "score" in report:
            health = report
        else:
            q_info = report.get("quality", {})
            raw_s = q_info.get("raw_score", report.get("key_metrics", {}).get("Data Quality Score", 100))
            if isinstance(raw_s, str):
                cleaned_str = raw_s.split("/")[0].replace(",", "").strip()
                try:
                    score_val = float(cleaned_str)
                except ValueError:
                    score_val = 100.0
            else:
                try:
                    score_val = float(raw_s)
                except (ValueError, TypeError):
                    score_val = 100.0

            prof_info = report.get("profile", {})
            missing_map = prof_info.get("missing_pct", {})
            avg_missing = (
                float(sum(missing_map.values()) / max(len(missing_map), 1))
                if isinstance(missing_map, dict) and missing_map
                else 0.0
            )
            dupes = prof_info.get(
                "duplicate_row_count",
                report.get("cleaning_summary", {}).get("duplicates_removed", 0),
            )
            type_cnt = sum(1 for iss in q_info.get("issues", []) if "type" in str(iss).lower())

            health = {
                "score": score_val,
                "missing_pct": avg_missing,
                "duplicate_rows": dupes,
                "type_issues": type_cnt,
            }

    score = float(health.get("score", 100.0))
    missing_pct = float(health.get("missing_pct", 0.0))
    duplicate_rows = int(health.get("duplicate_rows", 0))
    type_issues = int(health.get("type_issues", 0))

    st.subheader("Dataset Health")
    st.metric("Quality Score", f"{score:.0f}/100")

    c1, c2, c3 = st.columns(3)
    c1.metric("Missing Values %", f"{missing_pct:.1f}%")
    c2.metric("Duplicate Rows", f"{duplicate_rows:,}")
    c3.metric("Type Issues", f"{type_issues:,}")

    if score < 70:
        st.warning("Dataset has quality issues. Consider cleaning before analysis.")
    elif score >= 90:
        st.success("Dataset looks clean.")


def render_auto_report(report: dict[str, Any]) -> None:
    """Render auto-generated executive dataset report in Streamlit UI."""
    render_dataset_health(report)
    st.markdown("---")

    title = report.get("title", "Auto-Analysis Report")
    dataset_type = report.get("dataset_type", "generic")
    key_entity = report.get("key_entity", "record")
    gen_at = report.get("generated_at", "")

    st.title(title)
    st.caption(f"Dataset type: {dataset_type} | Entity: {key_entity} | Generated: {gen_at}")

    # Key metrics tiles
    metrics = report.get("key_metrics", {})
    if metrics:
        cols = st.columns(min(4, max(1, len(metrics))))
        for i, (k, v) in enumerate(metrics.items()):
            cols[i % len(cols)].metric(k, str(v))

    # Executive Summary
    exec_summary = report.get("executive_summary", "")
    if exec_summary:
        st.info(exec_summary)

    # Sections
    sections = report.get("sections", [])
    for sec_idx, sec in enumerate(sections):
        if sec.get("skipped"):
            continue
        sec_title = sec.get("section_title", sec.get("title", "Analysis Section"))
        with st.expander(sec_title, expanded=False):
            st.write(sec.get("content", ""))
            tbl_data = sec.get("table")
            if tbl_data:
                df_tbl = pd.DataFrame(tbl_data) if isinstance(tbl_data, list) else tbl_data
                render_safe_table(df_tbl)
            for chart_idx, chart in enumerate(sec.get("charts", [])):
                render_plotly_chart(chart, key=f"auto_report_sec_{sec_idx}_chart_{chart_idx}")
            if sec.get("insight"):
                st.caption(f"💡 {sec['insight']}")

    # Recommendations
    recs = report.get("recommendations", [])
    if recs:
        st.subheader("Recommendations")
        for r in recs:
            st.markdown(f"- {r}")

    # Data Limitations
    limitations = report.get("data_limitations", [])
    if limitations:
        st.warning("⚠️ Data Limitations\n" + "\n".join(f"• {l}" for l in limitations))


# --- SIDEBAR: Dataset Upload & Health Inspector ---
with st.sidebar:
    st.title("🤖 DataPilot AI")
    st.caption("Local Conversational Data Scientist & BI Assistant")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload CSV, JSON, Excel, or Parquet (Select one or several)",
        type=["csv", "xlsx", "json", "parquet"],
        accept_multiple_files=True,
    )

    # Backend API connectivity check
    backend_online = False
    try:
        health_check = api_request("GET", "/health", timeout=1.5)
        backend_online = health_check.status_code == 200 and health_check.json().get("status") == "healthy"
    except Exception:
        backend_online = False

    if backend_online:
        st.caption("🟢 Backend API Connected (`" + API_URL + "`)")
    else:
        st.warning(f"⚠️ Backend API is offline at `{API_URL}`. Start it by running `python main.py` in another terminal.")

    custom_sheet_name = ""
    custom_table_name = ""
    if uploaded and len(uploaded) == 1:
        with st.expander("⚙️ Upload Options (Optional)", expanded=False):
            if uploaded[0].name.lower().endswith(".xlsx"):
                custom_sheet_name = st.text_input("Excel Sheet Name (optional)", value="", key="upload_sheet_name").strip()
            custom_table_name = st.text_input("Target Table Name (optional)", value="", key="upload_table_name").strip()

    preview_before_load = st.checkbox("Preview & approve cleaning before loading", value=False)

    if uploaded and preview_before_load and len(uploaded) == 1 and st.button("🔍 Preview Cleaning", use_container_width=True):
        with st.spinner("Validating file and previewing cleaning changes..."):
            try:
                preview_data = {"sheet_name": custom_sheet_name} if custom_sheet_name else None
                prev_res = api_request(
                    "POST",
                    "/upload/preview",
                    files={"file": (uploaded[0].name, uploaded[0].getvalue())},
                    data=preview_data,
                    timeout=30,
                )
                prev_res.raise_for_status()
                st.session_state.pending_preview = prev_res.json()
                st.rerun()
            except Exception as exc:
                st.error(f"Preview failed: {exc}")

    if st.session_state.pending_preview:
        prev = st.session_state.pending_preview
        cleaning_prev = prev.get("cleaning", {})
        rvc = cleaning_prev.get("raw_vs_clean", {})
        st.markdown("---")
        st.subheader("🧹 Cleaning Preview")
        st.caption(
            f"Table: `{prev.get('table_name')}` | "
            f"Raw: {rvc.get('rows_before', 0):,}×{rvc.get('columns_before', 0)} → "
            f"Clean: {rvc.get('rows_after', 0):,}×{rvc.get('columns_after', 0)} | "
            f"Score: {rvc.get('raw_score', 0)} → {rvc.get('clean_score', 0)}"
        )
        if cleaning_prev.get("audit_trail"):
            with st.expander("Cleaning Audit Trail", expanded=False):
                for entry in cleaning_prev["audit_trail"]:
                    st.markdown(f"- **{entry.get('step')}**: {entry.get('action')} ({entry.get('detail', '')})")
        raw_sample = prev.get("raw_sample") or []
        clean_sample = prev.get("clean_sample") or []
        if raw_sample or clean_sample:
            with st.expander("👀 Data Preview (Raw vs Clean Sample)", expanded=False):
                if raw_sample:
                    st.caption("Raw Sample (first 5 rows)")
                    render_safe_table(pd.DataFrame(raw_sample))
                if clean_sample:
                    st.caption("Clean Sample (first 5 rows)")
                    render_safe_table(pd.DataFrame(clean_sample))
        ap_c1, ap_c2 = st.columns(2)
        with ap_c1:
            if st.button("✅ Approve & Load", use_container_width=True):
                try:
                    ap_res = api_request("POST", f"/upload/approve/{prev['preview_id']}", timeout=30)
                    ap_res.raise_for_status()
                    job = ap_res.json()
                    job_id = job["job_id"]
                    st.session_state.last_upload = _poll_upload_job(job_id, total_files=1)
                    st.session_state.pending_preview = None
                    _invalidate_frontend_caches("all")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Approval failed: {exc}")
        with ap_c2:
            if st.button("❌ Cancel", use_container_width=True):
                try:
                    api_request("POST", f"/upload/reject/{prev['preview_id']}", timeout=10)
                except Exception:
                    pass
                st.session_state.pending_preview = None
                st.rerun()

    if uploaded and st.button("🚀 Load into Engine", use_container_width=True):
        with st.spinner("DataPilot is analyzing your dataset(s) and detecting table relationships..."):
            try:
                if len(uploaded) == 1:
                    files_payload = {"file": (uploaded[0].name, uploaded[0].getvalue())}
                else:
                    files_payload = [("files", (f.name, f.getvalue())) for f in uploaded]

                upload_form_data: dict[str, str] = {}
                if custom_sheet_name:
                    upload_form_data["sheet_name"] = custom_sheet_name
                if custom_table_name:
                    upload_form_data["table_name"] = custom_table_name

                response = api_request(
                    "POST",
                    "/upload",
                    files=files_payload,
                    data=upload_form_data or None,
                    timeout=30,
                )
                response.raise_for_status()
                job = response.json()
                job_id = job.get("job_id")
                if not job_id:
                    raise RuntimeError("Backend did not return an upload job ID.")

                upload_data = _poll_upload_job(job_id, total_files=len(uploaded))
                st.session_state.last_upload = upload_data
                _invalidate_frontend_caches("all")

                if "tables" in upload_data:
                    tbl_list = ", ".join([f"`{t}`" for t in upload_data["tables"]])
                    st.success(f"Successfully loaded {len(upload_data['tables'])} tables: {tbl_list}! Cross-table relationships have been analyzed.")
                else:
                    st.success(f"Successfully loaded {upload_data['rows']:,} rows into `{upload_data['table']}`! You can explore in Chat or view/download the full analysis in the **📊 Dataset Report** tab.")
                st.rerun()
            except Exception as e:
                st.error(f"Upload and analysis failed: {e}")

    if st.session_state.last_upload:
        last_up = st.session_state.last_upload
        upload_report = last_up.get("report")
        st.markdown("---")
        if upload_report:
            render_dataset_health(upload_report)
        elif last_up.get("cleaning"):
            render_dataset_health(last_up.get("cleaning", {}))

        cleaning = last_up.get("cleaning", {})
        if cleaning.get("columns_renamed"):
            with st.expander("Column Mapping"):
                st.json(cleaning["columns_renamed"])

    st.markdown("---")
    if st.button("🗑️ Reset Database & Clear Old Datasets", use_container_width=True):
        try:
            reset_res = api_request("POST", "/reset", admin=True, timeout=10)
            reset_res.raise_for_status()
        except Exception as exc:
            st.error(f"Database reset failed: {exc}")
        else:
            _clear_workspace_session_state(st.session_state)
            _invalidate_frontend_caches("all")
            st.success("Database and chat history cleared!")
            st.rerun()


# --- TABS: Chat Interface, Interactive Dashboard, SQL Explorer, ML Intelligence, Dataset Report, Relationships, Analysis History & Activity Feed ---
tab_chat, tab_dashboard, tab_sql, tab_ml, tab_report, tab_relations, tab_history, tab_activity = st.tabs([
    "💬 Chat Assistant",
    "📈 Interactive Dashboard",
    "🧾 SQL Explorer",
    "🧠 ML Intelligence",
    "📊 Dataset Report",
    "🔗 Table Relationships",
    "🕒 Analysis History",
    "📡 Activity Feed",
])

# Function to process user question
def process_question(user_prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    history_payload: list[dict[str, str]] = []
    for m in st.session_state.messages[-8:]:
        h_item: dict[str, str] = {
            "role": str(m.get("role", "user")),
            "content": str(m.get("content", "")),
        }
        if m.get("role") == "assistant" and m.get("final_sql"):
            h_item["final_sql"] = str(m["final_sql"])[:400]
        if m.get("table_name"):
            h_item["table_name"] = str(m["table_name"])[:100]
        history_payload.append(h_item)

    with st.spinner("Analyzing data & generating insights..."):
        try:
            res = api_request(
                "POST",
                "/query",
                json={"question": user_prompt, "history": history_payload},
                timeout=180,
            )
            res.raise_for_status()
            result: dict[str, Any] = res.json()

            answer_text = result.get("answer") or result.get("insight") or "No output generated."
            key_insights = result.get("key_insights") or []
            rows = result.get("results") or []
            df = pd.DataFrame(rows) if rows else None
            chart = result.get("chart")

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": answer_text,
                "data_frame": df,
                "chart": chart,
                "key_insights": key_insights,
                "final_sql": result.get("final_sql"),
                "sql_explanation": result.get("sql_explanation"),
                "recommendations": result.get("recommendations") or [],
                "limitations": result.get("limitations") or [],
                "anomaly": bool(result.get("anomaly", False)),
                "anomaly_details": result.get("anomaly_details"),
                "error": result.get("error"),
            }
            st.session_state.messages.append(assistant_msg)
            st.session_state.messages = _prune_chat_messages(st.session_state.messages)
            _invalidate_frontend_caches("history")

        except requests.RequestException as exc:
            err_msg = f"Query failed: {exc}"
            if exc.response is not None:
                err_msg += f" ({exc.response.text})"
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {err_msg}"})
            st.session_state.messages = _prune_chat_messages(st.session_state.messages)

    st.rerun()


# =============================================================================
# TAB 1: Conversational Chat Assistant
# =============================================================================
with tab_chat:
    st.title("💬 Conversational Data Assistant")
    st.caption("Ask questions in natural language, request dataset overviews, or search for trends and anomalies.")

    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(
                "Hello! I am your **AI Data Scientist**.\n\n"
                "Upload your dataset in the sidebar (e.g. Sales, Housing, HR records) and ask me anything:\n"
                "- *'What is this dataset about?'*\n"
                "- *'Show top 5 records by revenue'* \n"
                "- *'Identify anomalies or unusual values'* \n"
                "- *'What are the key statistical trends?'*"
            )

    for idx_msg, msg in enumerate(st.session_state.messages):
        avatar = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            df = msg.get("data_frame")
            if df is not None and not df.empty:
                render_safe_table(df)
            fig = None
            if "chart" in msg and msg["chart"] and df is not None and not df.empty:
                chart = msg["chart"]
                if chart.get("x") in df.columns and (chart.get("y") in df.columns or chart.get("chart_type") == "histogram"):
                    fig = render_plotly_chart(chart, df_override=df, key=f"chat_chart_{idx_msg}")
            if (df is not None and not df.empty) or fig is not None:
                if st.checkbox("📥 Export CSV / Chart HTML", value=False, key=f"show_export_{idx_msg}"):
                    exp_c1, exp_c2 = st.columns(2)
                    if df is not None and not df.empty:
                        with exp_c1:
                            st.download_button(
                                label="📥 Export Results CSV",
                                data=_build_chat_csv_export(df),
                                file_name=f"query_results_{idx_msg}.csv",
                                mime="text/csv",
                                key=f"chat_csv_{idx_msg}",
                            )
                    if fig is not None:
                        with exp_c2:
                            st.download_button(
                                label="📥 Export Chart (HTML)",
                                data=_build_chat_chart_html(fig),
                                file_name=f"chart_{idx_msg}.html",
                                mime="text/html",
                                key=f"chat_chart_dl_{idx_msg}",
                            )
            if msg.get("error"):
                st.error(f"Execution error: {msg['error']}")
            anom_det = msg.get("anomaly_details")
            if msg.get("anomaly") and isinstance(anom_det, dict):
                st.warning(
                    f"⚠️ Anomaly detected: {anom_det.get('anomaly_count', 0)} anomalous row(s) "
                    f"(metric: `{anom_det.get('affected_metric') or 'numeric'}`, "
                    f"severity: {anom_det.get('severity', 'medium')})."
                )
            if msg.get("final_sql") or msg.get("sql_explanation"):
                with st.expander("🧾 Executed SQL & Explanation", expanded=False):
                    if msg.get("final_sql"):
                        st.code(msg["final_sql"], language="sql")
                    if msg.get("sql_explanation"):
                        st.markdown(msg["sql_explanation"])
            if msg.get("key_insights"):
                st.markdown("**💡 Key Insights:**")
                for insight in msg["key_insights"]:
                    st.markdown(f"- {insight}")
            if msg.get("recommendations"):
                st.markdown("**🎯 Recommendations:**")
                for rec in msg["recommendations"]:
                    st.markdown(f"- {rec}")
            if msg.get("limitations"):
                st.caption("⚠️ Limitations: " + " | ".join(str(lim) for lim in msg["limitations"]))

    prompt = st.chat_input("Ask a question about your data...")
    if prompt and prompt.strip():
        process_question(prompt.strip())


# =============================================================================
# TAB 2: Interactive Analytics Dashboard & Hierarchical Drill-Down
# =============================================================================
with tab_dashboard:
    from app.services.dashboard import compute_kpi_cards, detect_hierarchy

    st.header("📈 Interactive Analytics Dashboard")
    st.caption("Explore KPIs, filter by date and categories, cross-filter charts, drill down hierarchies, and export CSV/HTML.")

    dash_datasets = []
    try:
        dash_datasets = [d["table_name"] for d in get_datasets_list()]
    except Exception as exc:
        st.warning(f"Could not load datasets for Dashboard: {exc}")

    if not dash_datasets:
        st.info("ℹ️ Upload a dataset in the sidebar to launch the Interactive Dashboard.")
    else:
        if "dash_drill_filters" not in st.session_state:
            st.session_state.dash_drill_filters = {}

        d_c1, d_c2, d_c3 = st.columns([2, 2, 1])
        with d_c1:
            dash_table = st.selectbox("Dataset", options=dash_datasets, key="dash_table_select")
            if st.session_state.get("dash_active_table") != dash_table:
                st.session_state.dash_drill_filters = {}
                st.session_state.dash_active_table = dash_table
        with d_c2:
            # Fetch columns for metric & hierarchy selection
            dash_cols: list[str] = []
            try:
                rep_json = _fetch_dataset_report_cached(API_URL, _auth_cache_key(), dash_table)
                dash_cols = [c["name"] for c in rep_json.get("profile", {}).get("columns", [])]
            except Exception:
                pass
            hierarchy = detect_hierarchy(dash_cols)
            raw_filters = dict(st.session_state.dash_drill_filters)
            current_filters = (
                {k: v for k, v in raw_filters.items() if k in dash_cols}
                if dash_cols
                else raw_filters
            )
            if current_filters != raw_filters:
                st.session_state.dash_drill_filters = current_filters
            active_level = min(len(current_filters), len(hierarchy))
            next_group_by = hierarchy[active_level] if active_level < len(hierarchy) else None
            metric_options = [c for c in dash_cols if c not in hierarchy] or dash_cols
            dash_metric = st.selectbox("Primary Metric", options=metric_options or ["count"], key="dash_metric_select")
        with d_c3:
            st.write("")
            st.write("")
            if st.button("🔄 Reset Dashboard", key="dash_reset_btn", use_container_width=True):
                st.session_state.dash_drill_filters = {}
                st.rerun()

        # Breadcrumb & Up-One-Level controls
        if current_filters:
            crumbs = " > ".join(["All"] + [f"{k}: {v}" for k, v in current_filters.items()])
            b_c1, b_c2 = st.columns([4, 1])
            with b_c1:
                st.markdown(f"**Drill-Down Path:** `{crumbs}`")
            with b_c2:
                if st.button("⬅️ Up One Level", key="dash_up_btn", use_container_width=True):
                    last_key = list(current_filters.keys())[-1]
                    current_filters.pop(last_key, None)
                    st.session_state.dash_drill_filters = current_filters
                    st.rerun()

        # Execute validated drill-down query against DuckDB
        drill_payload = None
        try:
            dd_res = api_request(
                "POST",
                "/query/drilldown",
                json={
                    "table_name": dash_table,
                    "filters": current_filters,
                    "group_by": next_group_by,
                    "metric_col": dash_metric if dash_metric in dash_cols else None,
                    "limit": 200,
                },
                timeout=20,
            )
            if dd_res.ok:
                drill_payload = dd_res.json()
            else:
                st.error(f"Dashboard query failed ({_extract_response_error(dd_res)})")
        except Exception as exc:
            st.error(f"Dashboard query failed: {exc}")

        if drill_payload:
            dd_df = pd.DataFrame(drill_payload.get("results", []))
            if dd_df.empty:
                st.warning("No records match the current filters.")
            else:
                # Date & Categorical Filters on the returned view
                with st.expander("🎛️ Date & Categorical Filters", expanded=False):
                    f_df = dd_df.copy()
                    for col in f_df.columns:
                        if pd.api.types.is_datetime64_any_dtype(f_df[col]) or "date" in col.lower():
                            parsed_dates = pd.to_datetime(f_df[col], errors="coerce")
                            if parsed_dates.notna().any():
                                min_d, max_d = parsed_dates.min().date(), parsed_dates.max().date()
                                picked = st.date_input(f"Filter {col}", value=(min_d, max_d), key=f"f_date_{col}")
                                if isinstance(picked, (tuple, list)) and len(picked) == 2:
                                    mask = (parsed_dates.dt.date >= picked[0]) & (parsed_dates.dt.date <= picked[1])
                                    f_df = f_df[mask]
                        elif f_df[col].dtype == object and 1 < f_df[col].nunique() <= 25:
                            opts = sorted(f_df[col].dropna().astype(str).unique().tolist())
                            chosen = st.multiselect(f"Filter {col}", options=opts, default=opts, key=f"f_cat_{col}")
                            if chosen:
                                f_df = f_df[f_df[col].astype(str).isin(chosen)]
                    dd_df = f_df

                # KPI Summary Cards
                kpi_cards = compute_kpi_cards(dd_df)
                if kpi_cards:
                    k_cols = st.columns(len(kpi_cards))
                    for idx, card in enumerate(kpi_cards):
                        k_cols[idx].metric(card["label"], card["value"])

                # Interactive Chart + Drill-down selector
                chart_spec = drill_payload.get("chart")
                if chart_spec and not dd_df.empty:
                    alts = chart_spec.get("alternatives", ["bar", "line", "pie", "area"])
                    chosen_type = st.selectbox("Chart Type", options=alts, index=0, key="dash_chart_type")
                    chart_spec = {**chart_spec, "chart_type": chosen_type}
                    fig = render_plotly_chart(chart_spec, df_override=dd_df, key="dash_main_chart", on_select="rerun")

                    # Check Plotly click selection for drill-down
                    sel_state = st.session_state.get("dash_main_chart", {})
                    sel_points = sel_state.get("selection", {}).get("points", []) if isinstance(sel_state, dict) else []
                    if sel_points and next_group_by:
                        clicked_val = sel_points[0].get("x") or sel_points[0].get("label")
                        if clicked_val is not None and current_filters.get(next_group_by) != clicked_val:
                            current_filters[next_group_by] = clicked_val
                            st.session_state.dash_drill_filters = current_filters
                            st.rerun()

                    if next_group_by and next_group_by in dd_df.columns:
                        dd_choices = dd_df[next_group_by].dropna().astype(str).unique().tolist()
                        dd_c1, dd_c2 = st.columns([3, 1])
                        with dd_c1:
                            selected_val = st.selectbox(
                                f"Drill down into {next_group_by}",
                                options=[""] + dd_choices,
                                key="dash_dd_select",
                            )
                        with dd_c2:
                            st.write("")
                            st.write("")
                            if selected_val and st.button("🔎 Drill Down", key="dash_dd_btn", use_container_width=True):
                                current_filters[next_group_by] = selected_val
                                st.session_state.dash_drill_filters = current_filters
                                st.rerun()

                render_safe_table(dd_df)

                ex_c1, ex_c2 = st.columns(2)
                with ex_c1:
                    st.download_button(
                        label="📥 Export Filtered Data (CSV)",
                        data=dd_df.to_csv(index=False),
                        file_name=f"{dash_table}_filtered.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with ex_c2:
                    if chart_spec and "fig" in locals() and fig is not None:
                        st.download_button(
                            label="📥 Export Visualization (HTML)",
                            data=fig.to_html(full_html=True, include_plotlyjs="cdn"),
                            file_name=f"{dash_table}_chart.html",
                            mime="text/html",
                            use_container_width=True,
                        )

                with st.expander("🧾 Executed Drill-Down SQL", expanded=False):
                    st.code(drill_payload.get("sql", ""), language="sql")


# =============================================================================
# TAB: SQL Explorer (Read-Only DuckDB Execution)
# =============================================================================
with tab_sql:
    st.header("🧾 SQL Explorer")
    st.caption("Execute validated read-only DuckDB SELECT/WITH queries directly against your loaded tables.")

    sql_datasets = []
    try:
        sql_datasets = [d["table_name"] for d in get_datasets_list()]
    except Exception:
        pass

    if not sql_datasets:
        st.info("ℹ️ Upload a dataset in the sidebar to run SQL queries.")
    else:
        with st.expander("📚 Available Tables & Columns", expanded=False):
            sch_c1, sch_c2 = st.columns([3, 1])
            with sch_c1:
                show_schemas = st.checkbox("Load table & column schemas", value=False, key="sql_show_schemas")
            with sch_c2:
                if st.button("🔄 Refresh Schemas", key="sql_refresh_schemas_btn", use_container_width=True):
                    _invalidate_frontend_caches("datasets")
                    st.rerun()
            if show_schemas:
                for tbl_name in sql_datasets:
                    try:
                        rep_json = _fetch_dataset_report_cached(API_URL, _auth_cache_key(), tbl_name)
                        cols_meta = rep_json.get("profile", {}).get("columns", [])
                        cols_str = ", ".join(f"`{c['name']}` ({c.get('type', 'TEXT')})" for c in cols_meta)
                        st.markdown(f"- **`{tbl_name}`**: {cols_str}")
                    except Exception:
                        st.markdown(f"- **`{tbl_name}`**")
            else:
                st.caption("Tables: " + ", ".join(f"`{t}`" for t in sql_datasets) + " — enable **Load table & column schemas** to inspect columns.")

        default_sql = f'SELECT * FROM "{sql_datasets[0]}" LIMIT 10;'
        _sync_sql_explorer_state(st.session_state, sql_datasets, default_sql)
        sql_input = st.text_area(
            "SQL Query (SELECT / WITH only)",
            height=140,
            key="sql_explorer_input",
        )
        run_col, _ = st.columns([1, 4])
        with run_col:
            run_sql_clicked = st.button("▶️ Execute SQL", key="sql_explorer_run_btn", use_container_width=True)

        if run_sql_clicked:
            st.session_state["sql_explorer_query"] = sql_input
            if not sql_input.strip():
                st.error("Please enter a SQL query.")
            else:
                try:
                    sql_res = api_request("POST", "/sql", json={"sql": sql_input}, timeout=30)
                    if sql_res.ok:
                        st.session_state["sql_explorer_result"] = sql_res.json()
                        st.session_state["sql_explorer_error"] = None
                    else:
                        detail = sql_res.json().get("detail", sql_res.text) if "application/json" in sql_res.headers.get("content-type", "") else sql_res.text
                        st.session_state["sql_explorer_result"] = None
                        st.session_state["sql_explorer_error"] = detail
                except Exception as exc:
                    st.session_state["sql_explorer_result"] = None
                    st.session_state["sql_explorer_error"] = str(exc)

        if st.session_state.get("sql_explorer_error"):
            st.error(f"SQL Error: {st.session_state['sql_explorer_error']}")

        sql_payload = st.session_state.get("sql_explorer_result")
        if sql_payload:
            st.success(
                f"Executed in {sql_payload.get('elapsed_ms', 0):.1f} ms — "
                f"{sql_payload.get('row_count', 0):,} row(s) returned."
            )
            sql_df = pd.DataFrame(sql_payload.get("results", []))
            if not sql_df.empty:
                render_safe_table(sql_df)
                st.download_button(
                    label="📥 Export SQL Results (CSV)",
                    data=sql_df.to_csv(index=False),
                    file_name="sql_query_results.csv",
                    mime="text/csv",
                    key="sql_explorer_csv_dl",
                )
            else:
                st.info("Query executed successfully and returned 0 rows.")
            with st.expander("🧾 Validated SQL Executed", expanded=False):
                st.code(sql_payload.get("sql", ""), language="sql")


# =============================================================================
# TAB: ML Intelligence & Explainability
# =============================================================================
with tab_ml:
    st.header("🧠 ML Intelligence & Explainability")
    st.caption(
        "Run backend ML workflows (Anomaly Detection with SHAP explanations, Forecasting, "
        "Customer Segmentation, Churn Prediction, and Root Cause Analysis)."
    )

    ml_datasets = []
    try:
        ml_datasets = [d["table_name"] for d in get_datasets_list()]
    except Exception:
        pass

    if not ml_datasets:
        st.info("ℹ️ Upload a dataset in the sidebar to run ML analyses.")
    else:
        ml_table = st.selectbox("Select Dataset", options=ml_datasets, key="ml_table_select")
        ml_cols_meta: list[dict[str, Any]] = []
        try:
            ml_rep = _fetch_dataset_report_cached(API_URL, _auth_cache_key(), ml_table)
            ml_cols_meta = ml_rep.get("profile", {}).get("columns", [])
        except Exception:
            pass

        all_ml_cols = [c["name"] for c in ml_cols_meta]
        numeric_ml_cols = [
            c["name"] for c in ml_cols_meta
            if any(t in str(c.get("type", "")).upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT"))
            and not c.get("is_candidate_id")
            and not str(c["name"]).lower().endswith("_id")
            and str(c["name"]).lower() != "id"
        ] or all_ml_cols
        date_ml_cols = [
            c["name"] for c in ml_cols_meta
            if any(t in str(c.get("type", "")).upper() for t in ("DATE", "TIME", "TIMESTAMP"))
            or any(k in str(c["name"]).lower() for k in ("date", "time", "month", "year"))
        ] or all_ml_cols

        ml_sub_anom, ml_sub_fc, ml_sub_seg, ml_sub_churn, ml_sub_rca = st.tabs([
            "🚨 Anomaly Detection (SHAP)",
            "📈 Forecasting",
            "👥 Customer Segmentation",
            "📉 Churn Prediction",
            "🔍 Root Cause Analysis",
        ])

        with ml_sub_anom:
            st.caption("Uses IsolationForest + SHAP feature attribution (with statistical Z-score fallback).")
            if st.button("Run Anomaly Detection", key=f"ml_run_anom_{ml_table}"):
                try:
                    r = api_request("POST", "/ml/analyze", json={"table_name": ml_table, "task": "anomaly"}, timeout=60)
                    r.raise_for_status()
                    st.session_state[f"ml_res_anom_{ml_table}"] = r.json()
                except Exception as exc:
                    st.error(f"Anomaly detection failed: {exc}")

            anom_res = st.session_state.get(f"ml_res_anom_{ml_table}")
            if anom_res:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Has Anomaly", str(anom_res.get("has_anomaly", False)))
                c2.metric("Anomaly Count", f"{anom_res.get('anomaly_count', 0):,}")
                c3.metric("Affected Metric", str(anom_res.get("affected_metric") or "-"))
                c4.metric("Method", str(anom_res.get("method") or "-"))
                if anom_res.get("anomaly_columns"):
                    st.caption("Influential Columns: " + ", ".join(f"`{c}`" for c in anom_res["anomaly_columns"]))
                if anom_res.get("explanations"):
                    st.subheader("SHAP / Feature Explanations")
                    render_safe_table(pd.DataFrame(anom_res["explanations"]))
                anom_rows = anom_res.get("anomaly_rows") or []
                if anom_rows:
                    st.subheader("Flagged Anomalous Records")
                    anom_df = pd.DataFrame(anom_rows)
                    render_safe_table(anom_df)
                    affected = anom_res.get("affected_metric")
                    if affected and affected in anom_df.columns:
                        fig_anom = px.bar(
                            anom_df.reset_index(),
                            x="index",
                            y=affected,
                            title=f"Flagged Anomalies ({affected})",
                        )
                        st.plotly_chart(fig_anom, use_container_width=True, key=f"ml_anom_chart_{ml_table}")

        with ml_sub_fc:
            fc_c1, fc_c2, fc_c3 = st.columns(3)
            with fc_c1:
                fc_date_col = st.selectbox("Date Column", options=date_ml_cols or [""], key=f"ml_fc_date_{ml_table}")
            with fc_c2:
                fc_val_col = st.selectbox("Value Column", options=numeric_ml_cols or [""], key=f"ml_fc_val_{ml_table}")
            with fc_c3:
                fc_horizon = st.slider("Forecast Horizon (periods)", min_value=1, max_value=24, value=6, key=f"ml_fc_hz_{ml_table}")

            if st.button("Run Forecast", key=f"ml_run_fc_{ml_table}"):
                try:
                    r = api_request(
                        "POST",
                        "/ml/analyze",
                        json={
                            "table_name": ml_table,
                            "task": "forecast",
                            "date_col": fc_date_col,
                            "value_col": fc_val_col,
                            "horizon": int(fc_horizon),
                        },
                        timeout=60,
                    )
                    r.raise_for_status()
                    st.session_state[f"ml_res_fc_{ml_table}"] = r.json()
                except Exception as exc:
                    st.error(f"Forecasting failed: {exc}")

            fc_res = st.session_state.get(f"ml_res_fc_{ml_table}")
            if fc_res:
                if fc_res.get("status") != "completed":
                    st.warning(f"Forecast {fc_res.get('status', 'skipped')}: {fc_res.get('reason', 'Insufficient time-series periods.')}")
                else:
                    perf = fc_res.get("model_performance", {})
                    p1, p2, p3 = st.columns(3)
                    p1.metric("Train / Test Periods", f"{perf.get('train_periods', 0)} / {perf.get('test_periods', 0)}")
                    p2.metric("MAE", f"{perf.get('mae', 0):.2f}")
                    p3.metric("RMSE", f"{perf.get('rmse', 0):.2f}")
                    fc_df = pd.DataFrame(fc_res.get("forecast", []))
                    if not fc_df.empty:
                        render_safe_table(fc_df)
                        x_fc = "period" if "period" in fc_df.columns else fc_df.columns[0]
                        y_series = [c for c in ("forecast", "lower_95", "upper_95") if c in fc_df.columns]
                        if not y_series:
                            y_series = [fc_df.columns[1] if len(fc_df.columns) > 1 else fc_df.columns[0]]
                        st.plotly_chart(
                            px.line(fc_df, x=x_fc, y=y_series, title=f"Forecast & 95% Bounds: {fc_val_col}"),
                            use_container_width=True,
                            key=f"ml_fc_chart_{ml_table}",
                        )

        with ml_sub_seg:
            if st.button("Run Segmentation", key=f"ml_run_seg_{ml_table}"):
                try:
                    r = api_request("POST", "/ml/analyze", json={"table_name": ml_table, "task": "segment"}, timeout=60)
                    r.raise_for_status()
                    st.session_state[f"ml_res_seg_{ml_table}"] = r.json()
                except Exception as exc:
                    st.error(f"Segmentation failed: {exc}")

            seg_res = st.session_state.get(f"ml_res_seg_{ml_table}")
            if seg_res:
                if seg_res.get("status") != "completed":
                    st.warning(f"Segmentation {seg_res.get('status', 'skipped')}: {seg_res.get('reason', 'Insufficient numeric features or rows.')}")
                else:
                    s1, s2 = st.columns(2)
                    s1.metric("Clusters", str(seg_res.get("n_clusters", 0)))
                    s2.metric("Silhouette Score", f"{seg_res.get('silhouette_score', 0):.3f}")
                    prof_df = pd.DataFrame(seg_res.get("cluster_profiles", []))
                    if not prof_df.empty:
                        render_safe_table(prof_df)
                        if "segment_id" in prof_df.columns and "size" in prof_df.columns:
                            st.plotly_chart(
                                px.bar(prof_df, x="segment_id", y="size", title="Segment Sizes"),
                                use_container_width=True,
                                key=f"ml_seg_chart_{ml_table}",
                            )

        with ml_sub_churn:
            churn_target = st.selectbox(
                "Target Column (optional, auto-detected if omitted)",
                options=["(auto-detect)"] + all_ml_cols,
                key=f"ml_churn_target_{ml_table}",
            )
            if st.button("Run Churn Prediction", key=f"ml_run_churn_{ml_table}"):
                payload: dict[str, Any] = {"table_name": ml_table, "task": "churn"}
                if churn_target != "(auto-detect)":
                    payload["target_col"] = churn_target
                try:
                    r = api_request("POST", "/ml/analyze", json=payload, timeout=60)
                    r.raise_for_status()
                    st.session_state[f"ml_res_churn_{ml_table}"] = r.json()
                except Exception as exc:
                    st.error(f"Churn prediction failed: {exc}")

            churn_res = st.session_state.get(f"ml_res_churn_{ml_table}")
            if churn_res:
                if churn_res.get("status") != "completed":
                    st.warning(f"Churn prediction {churn_res.get('status', 'skipped')}: {churn_res.get('reason', 'No binary churn target found.')}")
                else:
                    perf = churn_res.get("model_performance", {})
                    roc_val = perf.get("roc_auc")
                    ch1, ch2, ch3 = st.columns(3)
                    ch1.metric("ROC AUC", f"{roc_val:.3f}" if isinstance(roc_val, (int, float)) else "-")
                    ch2.metric("Accuracy", f"{perf.get('accuracy', 0):.3f}")
                    ch3.metric("F1 Score", f"{perf.get('f1', 0):.3f}")
                    factors = churn_res.get("top_risk_factors", [])
                    if factors:
                        factors_df = pd.DataFrame(factors)
                        render_safe_table(factors_df)
                        if "feature" in factors_df.columns and "coefficient" in factors_df.columns:
                            churn_fig = px.bar(
                                factors_df,
                                x="feature",
                                y="coefficient",
                                color="direction" if "direction" in factors_df.columns else None,
                                title="Churn Top Risk Factors",
                            )
                            st.plotly_chart(
                                churn_fig,
                                use_container_width=True,
                                key=f"ml_churn_chart_{ml_table}",
                            )

        with ml_sub_rca:
            rc_c1, rc_c2 = st.columns(2)
            with rc_c1:
                rca_val_col = st.selectbox("Metric Column", options=numeric_ml_cols or [""], key=f"ml_rca_val_{ml_table}")
            with rc_c2:
                rca_date_col = st.selectbox("Date Column (optional)", options=["(none)"] + date_ml_cols, key=f"ml_rca_date_{ml_table}")
            if st.button("Run Root Cause Analysis", key=f"ml_run_rca_{ml_table}"):
                payload = {"table_name": ml_table, "task": "root_cause", "value_col": rca_val_col}
                if rca_date_col != "(none)":
                    payload["date_col"] = rca_date_col
                try:
                    r = api_request("POST", "/ml/analyze", json=payload, timeout=60)
                    r.raise_for_status()
                    st.session_state[f"ml_res_rca_{ml_table}"] = r.json()
                except Exception as exc:
                    st.error(f"Root cause analysis failed: {exc}")

            rca_res = st.session_state.get(f"ml_res_rca_{ml_table}")
            if rca_res:
                if rca_res.get("status") != "completed":
                    st.warning(f"Root cause analysis {rca_res.get('status', 'skipped')}: {rca_res.get('reason', 'Insufficient data.')}")
                else:
                    st.write(rca_res.get("explanation", ""))
                    contributors = rca_res.get("top_contributors", [])
                    if contributors:
                        st.subheader("Top Dimensional Contributors")
                        drv_df = pd.DataFrame(contributors)
                        render_safe_table(drv_df)
                        if "category" in drv_df.columns and "contribution_pct" in drv_df.columns:
                            rca_fig = px.bar(
                                drv_df,
                                x="category",
                                y="contribution_pct",
                                color="dimension" if "dimension" in drv_df.columns else None,
                                title=f"Contribution % for {rca_val_col}",
                            )
                            st.plotly_chart(
                                rca_fig,
                                use_container_width=True,
                                key=f"ml_rca_chart_{ml_table}",
                            )
                    related = rca_res.get("related_metrics", [])
                    if related:
                        st.subheader("Co-Moving Numeric Metrics")
                        render_safe_table(pd.DataFrame(related))


# =============================================================================
# TAB 3: Persistent Dataset Report
# =============================================================================
with tab_report:
    st.header("📊 Persistent Dataset Report")
    st.caption("Automated schema profiling, domain identification, quality score comparison, and issue remediations.")

    # Fetch available datasets from API
    datasets_list = []
    try:
        datasets_list = get_datasets_list()
    except Exception:
        pass

    if not datasets_list and not st.session_state.last_upload:
        st.info("ℹ️ No dataset loaded yet. Please upload a dataset using the sidebar to view its comprehensive report.")
    else:
        table_names = [d["table_name"] for d in datasets_list] if datasets_list else []
        upload_state = st.session_state.last_upload or {}
        upload_table_names = (
            upload_state.get("tables", [])
            if isinstance(upload_state.get("tables", []), list)
            else []
        )
        if upload_state.get("table"):
            upload_table_names.append(upload_state["table"])
        available_table_names = list(dict.fromkeys(table_names + upload_table_names))
        default_tbl = available_table_names[0] if available_table_names else ""

        selected_table = st.selectbox(
            "Select Dataset Table",
            options=available_table_names or [default_tbl],
            index=0,
        )

        if selected_table:
            report_data = None
            try:
                report_data = _fetch_dataset_report_cached(API_URL, _auth_cache_key(), selected_table)
            except Exception as exc:
                st.caption(f"Note: API report query: {exc}")

            # Fallback to the upload response while the API report list catches up.
            if not report_data:
                if upload_state.get("table") == selected_table:
                    report_data = upload_state.get("report")
                else:
                    uploaded_reports = upload_state.get("uploaded", [])
                    for uploaded_item in uploaded_reports:
                        if uploaded_item.get("table") == selected_table:
                            report_data = uploaded_item.get("report")
                            break

            if not report_data:
                report_data = st.session_state.get(f"generated_report_{selected_table}")

            if not report_data:
                st.warning(f"⚠️ Report for `{selected_table}` is currently being assembled or was not found.")
                if st.button("🔄 Generate Report for This Table", key=f"gen_rep_{selected_table}", use_container_width=True):
                    with st.spinner(f"Generating report for `{selected_table}`..."):
                        try:
                            gen_res = api_request("GET", f"/datasets/{selected_table}/report", timeout=30)
                            gen_res.raise_for_status()
                            st.session_state[f"generated_report_{selected_table}"] = gen_res.json()
                            st.session_state.pop(f"report_html_{selected_table}", None)
                            _invalidate_frontend_caches("datasets")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Report generation failed: {exc}")
            else:
                render_dataset_health(report_data)
                st.markdown("---")

                q_info = report_data.get("quality", {})
                d_info = report_data.get("domain", {})
                prof_info = report_data.get("profile", {})
                columns_list = prof_info.get("columns", [])
                issues_list = q_info.get("issues", [])

                # Header metrics
                m1, m2, m3, m4 = st.columns(4)
                raw_s = q_info.get("raw_score", report_data.get("key_metrics", {}).get("Data Quality Score", 100))
                clean_s = q_info.get("clean_score", 100)
                m1.metric("Raw Quality Score", f"{raw_s}/100" if isinstance(raw_s, (int, float)) else str(raw_s))
                m2.metric("Clean Quality Score", f"{clean_s}/100" if isinstance(clean_s, (int, float)) else str(clean_s))
                m3.metric("Clean Rows", f"{report_data.get('rows_clean', prof_info.get('row_count', 0)):,}")
                m4.metric("Domain", d_info.get("domain", report_data.get("dataset_type", "General")).title())

                # Section 0: Senior AI Executive Summary
                exec_summary = report_data.get("executive_summary", "")
                if exec_summary:
                    st.markdown("---")
                    st.subheader("💡 Senior AI Executive Summary")
                    st.info(exec_summary)

                # Section 1: In-Depth Automated Findings & Charts
                sections = report_data.get("sections", [])
                active_secs = [s for s in sections if not s.get("skipped")]
                if active_secs:
                    st.markdown("---")
                    st.subheader("📊 In-Depth Statistical Findings & Charts")
                    for sec_idx, sec in enumerate(active_secs):
                        s_title = sec.get("section_title", "Analysis Finding")
                        with st.expander(s_title, expanded=False):
                            st.write(sec.get("content", ""))
                            tbl_data = sec.get("table")
                            if tbl_data:
                                df_tbl = pd.DataFrame(tbl_data) if isinstance(tbl_data, list) else tbl_data
                                render_safe_table(df_tbl)
                            for chart_idx, chart in enumerate(sec.get("charts", [])):
                                render_plotly_chart(chart, key=f"report_{selected_table}_sec_{sec_idx}_chart_{chart_idx}")
                            if sec.get("insight"):
                                st.caption(f"💡 {sec['insight']}")

                # Section 2: Business Recommendations
                recs = report_data.get("recommendations", [])
                if recs:
                    st.markdown("---")
                    st.subheader("🎯 Actionable Business Recommendations")
                    for r in recs:
                        st.markdown(f"- {r}")

                # Section 3: Data Limitations
                limitations = report_data.get("data_limitations", [])
                if limitations:
                    st.warning("⚠️ **Data Limitations & Constraints**\n" + "\n".join(f"• {l}" for l in limitations))

                st.markdown("---")

                # Section 4: Domain Classification & Suggested Questions
                st.subheader("🏷️ Domain Classification & Suggested Questions")
                domain_val = d_info.get("domain", report_data.get("dataset_type", "General")).title()
                st.markdown(f"**Domain:** `{domain_val}` ({d_info.get('confidence', 0.9):.0%} confidence)")
                if d_info.get("reason"):
                    st.markdown(f"**Reasoning:** {d_info.get('reason')}")
                if d_info.get("likely_kpis"):
                    st.markdown(f"**Likely KPIs:** {', '.join(d_info['likely_kpis'])}")
                if d_info.get("likely_dimensions"):
                    st.markdown(f"**Likely Dimensions:** {', '.join(d_info['likely_dimensions'])}")

                suggested_qs = d_info.get("suggested_questions", [])
                if suggested_qs:
                    st.markdown("**Click a suggested question to run it in the Chat Assistant:**")
                    q_cols = st.columns(min(5, max(1, len(suggested_qs))))
                    for idx, q_text in enumerate(suggested_qs[:5]):
                        with q_cols[idx % len(q_cols)]:
                            if st.button(f"❓ {q_text}", key=f"sq_btn_{idx}"):
                                st.session_state["report_question_submitted"] = q_text
                                process_question(q_text)
                    submitted_q = st.session_state.pop("report_question_submitted", None)
                    if submitted_q:
                        st.success(
                            f'Question submitted to **💬 Chat Assistant**: "{submitted_q}". '
                            "Open the **💬 Chat Assistant** tab to view the full response."
                        )

                st.markdown("---")

                # Section 5: Quality Issues & Suggestions
                st.subheader("⚠️ Quality Issues List & Recommendations")
                if issues_list:
                    for issue in issues_list:
                        sev = str(issue.get("severity", "medium")).lower()
                        card_class = f"issue-card-{sev}"
                        col_target = f"`{issue['column']}`" if issue.get("column") else "Table-level"
                        st.markdown(
                            f"""
                            <div class="{card_class}">
                                <strong>[{sev.upper()}] Target: {col_target}</strong><br>
                                {issue.get('description', '')}<br>
                                <em>💡 Suggestion: {issue.get('suggestion', '')}</em>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.success("✅ No quality issues detected!")

                st.markdown("---")

                # Section 6: Column Profiles Table
                st.subheader("📋 Column Profiles & Statistics")
                if columns_list:
                    table_rows = []
                    for col in columns_list:
                        stats_str = ""
                        if col.get("min") is not None and col.get("max") is not None:
                            stats_str += f"Range: [{col['min']}..{col['max']}] "
                        if col.get("mean") is not None:
                            stats_str += f"Mean: {col['mean']} "
                        if col.get("top_5"):
                            top_vals = ", ".join([f"{v.get('value')} ({v.get('count')})" for v in col["top_5"][:3]])
                            stats_str += f"Top: {top_vals}"

                        flags = []
                        if col.get("is_candidate_id"):
                            flags.append("ID")
                        if col.get("is_constant"):
                            flags.append("Constant")

                        table_rows.append({
                            "Column": col.get("name"),
                            "Type": col.get("type"),
                            "Null %": f"{col.get('null_pct', 0.0):.1f}%",
                            "Distinct": col.get("distinct_count", 0),
                            "Statistics / Samples": stats_str or "-",
                            "Flags": ", ".join(flags) if flags else "-",
                        })
                    col_df = pd.DataFrame(table_rows)
                    render_safe_table(col_df)

                st.markdown("---")

                # Section 7: Download Dataset Reports (lazy HTML fetch)
                st.subheader("📥 Download Dataset Report")
                st.caption("Export this dataset analysis as a self-contained HTML file (with inline CSS) or raw JSON.")

                html_cache_key = f"report_html_{selected_table}"
                html_report_content = st.session_state.get(html_cache_key)

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    if not html_report_content:
                        if st.button("📄 Prepare HTML Report", key=f"prep_html_btn_{selected_table}", use_container_width=True):
                            with st.spinner("Preparing HTML report..."):
                                fetched_html = None
                                try:
                                    html_res = api_request("GET", f"/datasets/{selected_table}/report.html", timeout=15)
                                    if html_res.ok and html_res.text.strip():
                                        fetched_html = html_res.text
                                except Exception:
                                    pass
                                if not fetched_html:
                                    try:
                                        from app.services.report_renderer import render_report_html
                                        fetched_html = render_report_html(report_data)
                                    except Exception as e:
                                        st.warning(f"HTML report unavailable: {e}")
                                if fetched_html:
                                    st.session_state[html_cache_key] = fetched_html
                                    st.rerun()
                    else:
                        st.download_button(
                            label="📥 Download Self-Contained HTML Report",
                            data=html_report_content,
                            file_name=f"{selected_table}_dataset_report.html",
                            mime="text/html",
                            key=f"dl_html_btn_{selected_table}",
                            use_container_width=True,
                        )

                with dl_col2:
                    st.download_button(
                        label="📥 Download JSON Report",
                        data=json.dumps(report_data, indent=2, default=str),
                        file_name=f"{selected_table}_dataset_report.json",
                        mime="application/json",
                        use_container_width=True,
                    )

                # Section 8: Dataset Version History & Comparison
                st.markdown("---")
                st.subheader("🧬 Dataset Version History & Comparison")
                versions_list: list[dict[str, Any]] = []
                try:
                    versions_list = _fetch_dataset_versions_cached(API_URL, _auth_cache_key(), selected_table)
                except Exception:
                    pass

                if not versions_list:
                    st.info("No persisted versions found for this dataset yet.")
                else:
                    render_safe_table(pd.DataFrame(versions_list))
                    ver_nums = [int(v["version"]) for v in versions_list if "version" in v]
                    if len(ver_nums) >= 2:
                        vc1, vc2, vc3 = st.columns([1, 1, 1])
                        with vc1:
                            from_v = st.selectbox("From Version", options=ver_nums, index=len(ver_nums) - 2, key=f"ver_from_{selected_table}")
                        with vc2:
                            to_v = st.selectbox("To Version", options=ver_nums, index=len(ver_nums) - 1, key=f"ver_to_{selected_table}")
                        with vc3:
                            st.write("")
                            st.write("")
                            if st.button("🔍 Compare Versions", key=f"ver_cmp_btn_{selected_table}", use_container_width=True):
                                try:
                                    cmp_res = api_request(
                                        "GET",
                                        f"/datasets/{selected_table}/compare",
                                        params={"from_version": from_v, "to_version": to_v},
                                        timeout=20,
                                    )
                                    if cmp_res.ok:
                                        st.session_state[f"ver_cmp_res_{selected_table}"] = cmp_res.json()
                                        _fetch_dataset_comparisons_cached.clear()
                                    else:
                                        st.error(f"Comparison failed: {cmp_res.text}")
                                except Exception as exc:
                                    st.error(f"Comparison failed: {exc}")

                        cmp_data = st.session_state.get(f"ver_cmp_res_{selected_table}")
                        if cmp_data:
                            st.json(cmp_data)
                    else:
                        st.caption("Upload a newer version of this dataset to compare schema, row, KPI, and quality changes.")

                    try:
                        hist_cmps = _fetch_dataset_comparisons_cached(API_URL, _auth_cache_key(), selected_table, 10)
                        if hist_cmps:
                            with st.expander("Past Version Comparisons", expanded=False):
                                render_safe_table(pd.DataFrame(hist_cmps))
                    except Exception:
                        pass

                # Section 9: Append Records to Dataset
                st.markdown("---")
                with st.expander(f"➕ Append Records to `{selected_table}`", expanded=False):
                    expected_cols = [c.get("name") for c in columns_list if c.get("name")]
                    if expected_cols:
                        st.caption("Expected columns: " + ", ".join(f"`{c}`" for c in expected_cols))
                    with st.form(f"append_records_form_{selected_table}"):
                        raw_records_json = st.text_area(
                            "Records JSON (array of objects or single object)",
                            value="",
                            placeholder='[{"col1": "val1", "col2": 123}]',
                            height=120,
                            key=f"append_records_input_{selected_table}",
                        )
                        append_submitted = st.form_submit_button("➕ Append Records", use_container_width=True)
                        if append_submitted:
                            if not raw_records_json.strip():
                                st.error("Please enter a JSON object or array of record objects.")
                            else:
                                try:
                                    parsed_records = json.loads(raw_records_json)
                                    if isinstance(parsed_records, dict):
                                        parsed_records = [parsed_records]
                                    if not isinstance(parsed_records, list) or not parsed_records or not all(
                                        isinstance(item, dict) for item in parsed_records
                                    ):
                                        st.error("Records must be a non-empty JSON object or array of JSON objects.")
                                    else:
                                        with st.spinner(f"Appending {len(parsed_records)} record(s) to `{selected_table}`..."):
                                            app_res = api_request(
                                                "POST",
                                                f"/datasets/{selected_table}/records",
                                                json={"records": parsed_records},
                                                timeout=20,
                                            )
                                            if app_res.ok:
                                                app_body = app_res.json()
                                                _fetch_datasets_cached.clear()
                                                _invalidate_frontend_caches("datasets")
                                                st.session_state.pop(f"generated_report_{selected_table}", None)
                                                st.session_state.pop(f"report_html_{selected_table}", None)
                                                st.success(
                                                    f"Appended {app_body.get('appended_rows', len(parsed_records))} row(s) "
                                                    f"to `{selected_table}` ({len(app_body.get('events_emitted', []))} event(s) emitted)."
                                                )
                                            else:
                                                detail = (
                                                    app_res.json().get("detail", app_res.text)
                                                    if "application/json" in app_res.headers.get("content-type", "")
                                                    else app_res.text
                                                )
                                                st.error(f"Append failed: {detail}")
                                except json.JSONDecodeError as exc:
                                    st.error(f"Invalid JSON: {exc}")
                                except Exception as exc:
                                    st.error(f"Append failed: {exc}")

# =============================================================================
# TAB 3: Cross-Table Relationships & Joins
# =============================================================================
with tab_relations:
    st.header("🔗 Cross-Table Relationships & Join Management")
    st.caption("Automatically detected foreign keys and relationships across workspace tables (matches name similarity, type compatibility, and >=90% value overlap).")

    # Action bar: re-scan and counts
    c_btn, c_stat = st.columns([1, 3])
    with c_btn:
        if st.button("🔄 Re-Scan Relationships", use_container_width=True):
            try:
                detect_resp = api_request("POST", "/relationships/detect", timeout=30)
                if detect_resp.ok:
                    _invalidate_frontend_caches("relationships")
                    st.success("Scanned tables for relationships!")
                    st.rerun()
                else:
                    st.error(f"Detection failed ({_extract_response_error(detect_resp)})")
            except Exception as e:
                st.error(f"Detection failed: {e}")

    # Fetch relationships
    relationships = []
    try:
        relationships = _fetch_relationships_cached(API_URL, _auth_cache_key())
    except Exception as exc:
        st.warning(f"Could not load relationships: {exc}")

    with c_stat:
        confirmed_count = sum(1 for r in relationships if r.get("status") == "confirmed")
        suggested_count = sum(1 for r in relationships if r.get("status") == "suggested")
        st.write(f"**Total Relationships:** {len(relationships)} | **Confirmed:** {confirmed_count} | **Suggested:** {suggested_count}")

    st.markdown("---")

    if not relationships:
        st.info("ℹ️ No relationships detected yet. Upload two or more related tables (e.g., customers and orders) to automatically detect foreign keys.")
    else:
        # Relationship Graph Visualization
        try:
            import math
            import plotly.graph_objects as go

            nodes = sorted({r["from_table"] for r in relationships} | {r["to_table"] for r in relationships})
            pos = {
                n: (math.cos(2 * math.pi * i / max(len(nodes), 1)), math.sin(2 * math.pi * i / max(len(nodes), 1)))
                for i, n in enumerate(nodes)
            }
            fig_rel = go.Figure()
            for r in relationships:
                x0, y0 = pos[r["from_table"]]
                x1, y1 = pos[r["to_table"]]
                st_str = str(r.get("status", "suggested")).lower()
                edge_color = "#10b981" if st_str == "confirmed" else ("#ef4444" if st_str == "rejected" else "#f59e0b")
                fig_rel.add_trace(go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line=dict(width=2, color=edge_color),
                    hoverinfo="text",
                    text=f"{r['from_table']}.{r['from_column']} -> {r['to_table']}.{r['to_column']} ({st_str})",
                    showlegend=False,
                ))
            fig_rel.add_trace(go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                text=nodes,
                textposition="top center",
                marker=dict(size=22, color="#3b82f6"),
                showlegend=False,
            ))
            fig_rel.update_layout(
                title="Table Relationship Graph",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
            )
            st.plotly_chart(fig_rel, use_container_width=True, key="relationships_network_graph")
        except Exception:
            pass

        st.subheader("📋 Detected & Confirmed Relationships")
        for rel in relationships:
            rel_id = rel["id"]
            status = rel.get("status", "suggested").lower()
            confidence = float(rel.get("confidence", 1.0)) * 100
            overlap = float(rel.get("overlap_ratio", 1.0)) * 100
            cardinality = rel.get("cardinality", "many-to-one")

            if status == "confirmed":
                status_badge = "🟢 CONFIRMED"
                bg_color = "#1e2d24"
                border_color = "#10b981"
            elif status == "rejected":
                status_badge = "🔴 REJECTED"
                bg_color = "#2d1e1e"
                border_color = "#ef4444"
            else:
                status_badge = "🟡 SUGGESTED"
                bg_color = "#2d261e"
                border_color = "#f59e0b"

            r_col1, r_col2, r_col3 = st.columns([3, 1, 1])
            with r_col1:
                st.markdown(
                    f"""
                    <div style="background-color: {bg_color}; border-left: 4px solid {border_color}; padding: 12px; border-radius: 6px; margin-bottom: 8px;">
                        <strong><code>{rel['from_table']}.{rel['from_column']}</code> ➔ <code>{rel['to_table']}.{rel['to_column']}</code></strong><br>
                        <span style="font-size: 0.9em; color: #94a3b8;">
                            Type: <strong>{cardinality}</strong> | Value Overlap: <strong>{overlap:.0f}%</strong> | Confidence: <strong>{confidence:.0f}%</strong> | Status: <strong>{status_badge}</strong>
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with r_col2:
                if status != "confirmed":
                    if st.button("✅ Confirm", key=f"conf_{rel_id}", use_container_width=True):
                        try:
                            conf_resp = api_request("POST", f"/relationships/{rel_id}/confirm", timeout=10)
                            conf_resp.raise_for_status()
                            _invalidate_frontend_caches("relationships")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to confirm: {e}")
                else:
                    if st.button("❌ Reject", key=f"rej_{rel_id}", use_container_width=True):
                        try:
                            rej_resp = api_request("POST", f"/relationships/{rel_id}/reject", timeout=10)
                            rej_resp.raise_for_status()
                            _invalidate_frontend_caches("relationships")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to reject: {e}")

            with r_col3:
                if st.button("🗑️ Delete", key=f"del_{rel_id}", use_container_width=True):
                    try:
                        del_rel_res = api_request("DELETE", f"/relationships/{rel_id}", admin=True, timeout=10)
                        del_rel_res.raise_for_status()
                        _invalidate_frontend_caches("relationships")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {e}")

    # Section to manually define or edit a relationship
    st.markdown("---")
    with st.expander("➕ Add or Edit Custom Relationship", expanded=False):
        all_dataset_tables = []
        try:
            all_dataset_tables = [d["table_name"] for d in get_datasets_list()]
        except Exception:
            pass

        if len(all_dataset_tables) < 2:
            st.caption("Upload at least two tables to manually connect relationships.")
        else:
            with st.form("custom_rel_form"):
                f_c1, f_c2 = st.columns(2)
                with f_c1:
                    src_tbl = st.selectbox("From (Child) Table", options=all_dataset_tables, index=0)
                    src_col = st.text_input("From Column (e.g. customer_id)", "")
                with f_c2:
                    tgt_tbl = st.selectbox("To (Parent) Table", options=[t for t in all_dataset_tables if t != src_tbl], index=0)
                    tgt_col = st.text_input("To Column (e.g. customer_id)", "")

                cardinality_choice = st.selectbox("Cardinality", ["many-to-one", "one-to-one", "many-to-many"])
                submitted = st.form_submit_button("Save Relationship", use_container_width=True)

                if submitted:
                    if src_tbl == tgt_tbl:
                        st.error("Source and target tables must be different.")
                    elif not src_col.strip() or not tgt_col.strip():
                        st.error("Please specify both from and to columns.")
                    else:
                        payload = {
                            "from_table": src_tbl,
                            "from_column": src_col.strip(),
                            "to_table": tgt_tbl,
                            "to_column": tgt_col.strip(),
                            "cardinality": cardinality_choice,
                            "confidence": 1.0,
                            "overlap_ratio": 1.0,
                            "status": "confirmed",
                        }
                        try:
                            save_resp = api_request("POST", "/relationships", json=payload, timeout=10)
                            if save_resp.ok:
                                _invalidate_frontend_caches("relationships")
                                st.success("Custom relationship saved!")
                                st.rerun()
                            else:
                                st.error(f"Failed to save: {save_resp.text}")
                        except Exception as e:
                            st.error(f"Save error: {e}")


# =============================================================================
# TAB 4: Persistent Analysis History
# =============================================================================
with tab_history:
    st.header("🕒 Persistent Analysis History")
    st.caption("Browse, search, reopen, and manage past analyses stored persistently in DuckDB.")

    h_col1, h_col2 = st.columns([4, 1])
    with h_col1:
        history_search = st.text_input("Search previous questions, SQL, or tables", value="", key="history_search_input")
    with h_col2:
        st.write("")
        st.write("")
        if st.button("🔄 Refresh", key="refresh_history_btn", use_container_width=True):
            _invalidate_frontend_caches("history")
            st.rerun()

    history_items: list[dict[str, Any]] = []
    try:
        endpoint = "/history/search" if history_search.strip() else "/history"
        history_items = _fetch_history_cached(
            API_URL, _auth_cache_key(), endpoint, history_search.strip(), 50
        )
    except Exception as exc:
        st.warning(f"Could not load analysis history: {exc}")

    if not history_items:
        st.info("ℹ️ No saved analyses found. Ask a question in the Chat Assistant to record an analysis.")
    else:
        for idx_hist, item in enumerate(history_items):
            aid = item.get("analysis_id", "")
            q_text = item.get("question", "(No question)")
            tbl = item.get("table_name") or "unknown"
            ver = item.get("dataset_version", 1)
            status = item.get("status", "success")
            ts = str(item.get("executed_at", ""))[:19].replace("T", " ")
            status_icon = "🟢" if status == "success" else "🔴"

            with st.expander(f"{status_icon} {q_text}  |  `{tbl}` (v{ver})  •  {ts}", expanded=False):
                st.markdown(item.get("answer") or "_No answer recorded._")

                if item.get("key_insights"):
                    st.markdown("**💡 Key Insights:**")
                    for ins in item["key_insights"]:
                        st.markdown(f"- {ins}")

                if item.get("generated_sql"):
                    st.markdown("**🧾 Generated SQL:**")
                    st.code(item["generated_sql"], language="sql")

                if item.get("sql_explanation"):
                    st.markdown("**🔍 SQL Explanation:**")
                    st.markdown(item["sql_explanation"])

                snap_rows = item.get("result_snapshot") or []
                snap_df = pd.DataFrame(snap_rows) if snap_rows else None
                if snap_df is not None and not snap_df.empty:
                    st.markdown(f"**📋 Result Snapshot ({item.get('row_count', len(snap_df)):,} rows):**")
                    render_safe_table(snap_df)
                    chart_cfg = item.get("chart")
                    if isinstance(chart_cfg, dict):
                        c_type = str(chart_cfg.get("chart_type") or chart_cfg.get("type") or "").lower()
                        c_x = chart_cfg.get("x")
                        c_y = chart_cfg.get("y")
                        if c_x in snap_df.columns and (c_type == "histogram" or c_y in snap_df.columns):
                            render_plotly_chart(chart_cfg, df_override=snap_df, key=f"history_chart_{aid}_{idx_hist}")

                act1, act2 = st.columns([1, 1])
                with act1:
                    if st.button("💬 Reopen in Chat", key=f"reopen_{aid}", use_container_width=True):
                        st.session_state.messages.append({"role": "user", "content": q_text})
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": item.get("answer") or "Loaded from history.",
                            "data_frame": snap_df,
                            "chart": item.get("chart"),
                            "key_insights": item.get("key_insights") or [],
                            "final_sql": item.get("generated_sql"),
                            "sql_explanation": item.get("sql_explanation"),
                            "recommendations": item.get("recommendations") or [],
                            "limitations": item.get("limitations") or [],
                            "table_name": tbl,
                        })
                        st.session_state.messages = _prune_chat_messages(st.session_state.messages)
                        st.success("Analysis reopened in the Chat Assistant tab!")
                with act2:
                    if st.button("🗑️ Delete Analysis", key=f"del_hist_{aid}", use_container_width=True):
                        try:
                            del_res = api_request("DELETE", f"/history/{aid}", admin=True, timeout=10)
                            if del_res.ok:
                                _invalidate_frontend_caches("history")
                                st.rerun()
                            else:
                                st.error(f"Delete failed: {del_res.text}")
                        except Exception as exc:
                            st.error(f"Delete failed: {exc}")


# =============================================================================
# TAB 6: Real-Time Monitoring & Activity Feed
# =============================================================================
with tab_activity:
    import streamlit.components.v1 as components

    st.header("📡 Real-Time Monitoring & Activity Feed")
    st.caption("Live WebSocket event stream and partial-refresh monitoring feed (no full-page reload required).")

    if os.getenv("DATAPILOT_API_KEY", "").strip():
        st.info("🔒 API authentication is enabled. Live events are streamed securely via the server-side activity feed below without exposing API credentials to the browser.")
    else:
        ws_url = build_browser_ws_url()
        if not ws_url:
            st.info("ℹ️ Live browser WebSocket stream is unavailable (`PUBLIC_API_URL` is missing or invalid). Using server-side activity polling below.")
        else:
            components.html(
            f"""
        <div style="font-family: sans-serif; background: #1e222d; color: #e0e6ed; border: 1px solid #2a2f3d; border-radius: 10px; padding: 12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong>⚡ Live WebSocket Stream</strong>
                <span id="ws-status" style="font-size:12px; color:#f59e0b;">Connecting...</span>
            </div>
            <div id="ws-events" style="max-height:180px; overflow-y:auto; font-size:13px;"></div>
        </div>
        <script>
        (function() {{
            const statusEl = document.getElementById("ws-status");
            const listEl = document.getElementById("ws-events");
            let retryMs = 1000;
            function renderEvent(ev) {{
                const row = document.createElement("div");
                row.style.cssText = "padding:6px 8px; margin-bottom:4px; border-left:3px solid " +
                    (ev.severity === "warning" || ev.severity === "critical" ? "#f59e0b" : "#10b981") +
                    "; background:#262a36; border-radius:4px;";
                const tag = document.createElement("strong");
                tag.textContent = "[" + (ev.event_type || "event") + "] ";
                const titleNode = document.createTextNode(String(ev.title || ""));
                const tsSpan = document.createElement("span");
                tsSpan.style.cssText = "color:#94a3b8;font-size:11px;";
                tsSpan.textContent = " (" + String(ev.created_at || "").slice(0, 19) + ")";
                const br = document.createElement("br");
                const msgSpan = document.createElement("span");
                msgSpan.style.color = "#cbd5e1";
                msgSpan.textContent = String(ev.message || "");
                row.append(tag, titleNode, tsSpan, br, msgSpan);
                listEl.prepend(row);
                while (listEl.children.length > 15) listEl.removeChild(listEl.lastChild);
            }}
            function connect() {{
                const ws = new WebSocket("{ws_url}");
                ws.onopen = () => {{
                    statusEl.textContent = "🟢 Connected";
                    statusEl.style.color = "#10b981";
                    retryMs = 1000;
                }};
                ws.onmessage = (msg) => {{
                    const data = JSON.parse(msg.data);
                    if (data.type === "snapshot" && Array.isArray(data.events)) {{
                        listEl.innerHTML = "";
                        data.events.slice().reverse().forEach(renderEvent);
                    }} else if (data.type === "event" && data.event) {{
                        renderEvent(data.event);
                    }}
                }};
                ws.onclose = () => {{
                    statusEl.textContent = "🟡 Reconnecting...";
                    statusEl.style.color = "#f59e0b";
                    setTimeout(connect, retryMs);
                    retryMs = Math.min(retryMs * 2, 10000);
                }};
            }}
            connect();
        }})();
        </script>
        """,
                height=240,
            )

    ev_c1, ev_c2 = st.columns([3, 1])
    with ev_c1:
        ev_filter = st.selectbox(
            "Filter Event Type",
            options=[
                "All",
                "dataset_uploaded",
                "new_data_ingested",
                "dataset_updated",
                "analysis_completed",
                "anomaly_detected",
                "kpi_threshold_breached",
                "automated_report_generated",
            ],
            key="activity_event_filter",
        )
    with ev_c2:
        st.write("")
        st.write("")
        if st.button("🔄 Check Updates", key="check_updates_btn", use_container_width=True):
            try:
                chk_res = api_request("POST", "/events/check-updates", timeout=10)
                if chk_res.ok:
                    cnt = len(chk_res.json().get("events_emitted", []))
                    st.success(f"Checked updates ({cnt} event(s) emitted).")
                else:
                    st.error(f"Update check failed ({_extract_response_error(chk_res)})")
            except Exception as exc:
                st.error(f"Update check failed: {exc}")

    def _render_activity_events_body(event_filter: str) -> None:
        try:
            params: dict[str, Any] = {"limit": 30}
            if event_filter != "All":
                params["event_type"] = event_filter
            res = api_request("GET", "/events", params=params, timeout=5)
            if not res.ok:
                st.warning(f"Could not load activity events ({_extract_response_error(res)})")
                return
            events = res.json()
        except Exception as exc:
            st.warning(f"Could not load activity events: {exc}")
            return

        if not events:
            st.info("No activity events recorded yet.")
            return

        for ev in events:
            sev = ev.get("severity", "info")
            icon = "⚠️" if sev in ("warning", "critical") else "✅"
            ts = str(ev.get("created_at", ""))[:19].replace("T", " ")
            st.markdown(f"{icon} **`{ev.get('event_type')}`** — {ev.get('title')}  \n{ev.get('message')} · _{ts}_")

    @st.fragment(run_every=5)
    def _poll_activity_fragment(event_filter: str) -> None:
        _render_activity_events_body(event_filter)

    act_c1, act_c2 = st.columns([2, 1])
    with act_c1:
        auto_refresh_events = st.checkbox(
            "🔄 Auto-refresh (5s)",
            value=False,
            key="activity_auto_refresh",
        )
    with act_c2:
        if st.button("🔄 Refresh Events", key="activity_manual_refresh_btn", use_container_width=True):
            st.rerun()

    if auto_refresh_events:
        _poll_activity_fragment(ev_filter)
    else:
        _render_activity_events_body(ev_filter)

    with st.expander("🚨 Register KPI Threshold Rule", expanded=False):
        with st.form("kpi_threshold_form"):
            t_tbl = st.text_input("Table Name", "")
            t_met = st.text_input("Metric Column", "")
            t_op = st.selectbox("Operator", [">", ">=", "<", "<="])
            t_val = st.number_input("Threshold Value", value=100.0)
            if st.form_submit_button("Save Threshold Rule"):
                if not t_tbl.strip() or not t_met.strip():
                    st.warning("Please provide both Table Name and Metric Column.")
                else:
                    try:
                        r = api_request(
                            "POST",
                            "/events/thresholds",
                            json={"table_name": t_tbl.strip(), "metric": t_met.strip(), "operator": t_op, "threshold": float(t_val)},
                            timeout=10,
                        )
                        if r.ok:
                            st.success("Threshold rule registered!")
                        else:
                            st.error(f"Failed to register rule ({_extract_response_error(r)})")
                    except Exception as exc:
                        st.error(f"Failed to register rule: {exc}")

    with st.expander("🤖 Automation Monitors & Schedules", expanded=False):
        auto_c1, auto_c2 = st.columns(2)
        with auto_c1:
            st.subheader("KPI Monitors")
            if st.button("▶️ Evaluate Monitors Now", key="eval_monitors_btn"):
                with st.spinner("Evaluating KPI monitors..."):
                    try:
                        ev_m = api_request("POST", "/automation/monitors/evaluate", timeout=20)
                        ev_m.raise_for_status()
                        _invalidate_frontend_caches("automation")
                        st.success(f"Monitors evaluated ({ev_m.json().get('triggered', 0)} triggered).")
                    except Exception as exc:
                        st.error(f"Evaluation failed: {exc}")
            with st.form("create_kpi_monitor_form"):
                st.markdown("**Create KPI Monitor**")
                km_tbl = st.text_input("Table Name", "", key="km_tbl")
                km_met = st.text_input("Metric Column", "", key="km_met")
                km_op = st.selectbox("Operator", [">", ">=", "<", "<="], key="km_op")
                km_thresh = st.number_input("Threshold Value", value=100.0, key="km_thresh")
                km_pct = st.number_input("Pct Change Threshold (0 = disabled)", min_value=0.0, value=0.0, key="km_pct")
                km_date = st.text_input("Date Column (optional)", "", key="km_date")
                if st.form_submit_button("➕ Create KPI Monitor", use_container_width=True):
                    if not km_tbl.strip() or not km_met.strip():
                        st.error("Table Name and Metric Column are required.")
                    else:
                        km_payload: dict[str, Any] = {
                            "table_name": km_tbl.strip(),
                            "metric": km_met.strip(),
                            "operator": km_op,
                            "threshold": float(km_thresh),
                            "enabled": True,
                        }
                        if km_pct > 0:
                            km_payload["pct_change_threshold"] = float(km_pct)
                        if km_date.strip():
                            km_payload["date_col"] = km_date.strip()
                        try:
                            with st.spinner("Creating KPI monitor..."):
                                km_res = api_request("POST", "/automation/monitors", json=km_payload, timeout=10)
                                km_res.raise_for_status()
                            _invalidate_frontend_caches("automation")
                            st.success("KPI monitor created!")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to create monitor: {exc}")
            try:
                monitors_data = _fetch_automation_cached(API_URL, _auth_cache_key(), "/automation/monitors")
                if monitors_data:
                    render_safe_table(pd.DataFrame(monitors_data))
                else:
                    st.caption("No KPI monitors configured.")
            except Exception:
                pass
            try:
                inv_data = _fetch_automation_cached(API_URL, _auth_cache_key(), "/automation/investigations", 10)
                if inv_data:
                    st.markdown("**Recent Investigations**")
                    render_safe_table(pd.DataFrame(inv_data))
            except Exception:
                pass

        with auto_c2:
            st.subheader("Scheduled Reports")
            with st.form("create_schedule_form"):
                st.markdown("**Create Scheduled Report**")
                sc_tbl = st.text_input("Table Name", "", key="sc_tbl")
                sc_freq = st.selectbox("Frequency", ["daily", "weekly", "monthly"], key="sc_freq")
                sc_val = st.text_input("Value Column (optional)", "", key="sc_val")
                sc_date = st.text_input("Date Column (optional)", "", key="sc_date")
                sc_rec = st.text_input("Recipient (optional)", "", key="sc_rec")
                if st.form_submit_button("➕ Create Schedule", use_container_width=True):
                    if not sc_tbl.strip():
                        st.error("Table Name is required.")
                    else:
                        sc_payload: dict[str, Any] = {
                            "table_name": sc_tbl.strip(),
                            "frequency": sc_freq,
                            "recipient": sc_rec.strip(),
                            "enabled": True,
                        }
                        if sc_val.strip():
                            sc_payload["value_col"] = sc_val.strip()
                        if sc_date.strip():
                            sc_payload["date_col"] = sc_date.strip()
                        try:
                            with st.spinner("Creating scheduled report..."):
                                sc_res = api_request("POST", "/automation/schedules", json=sc_payload, timeout=10)
                                sc_res.raise_for_status()
                            _invalidate_frontend_caches("automation")
                            st.success("Scheduled report created!")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to create schedule: {exc}")
            schedules_list: list[dict[str, Any]] = []
            try:
                schedules_list = _fetch_automation_cached(API_URL, _auth_cache_key(), "/automation/schedules")
                if schedules_list:
                    render_safe_table(pd.DataFrame(schedules_list))
                else:
                    st.caption("No scheduled reports configured.")
            except Exception:
                pass
            if schedules_list:
                sched_ids = [str(s["schedule_id"]) for s in schedules_list if s.get("schedule_id")]
                if sched_ids:
                    chosen_sched = st.selectbox("Select Schedule to Run", options=sched_ids, key="run_sched_select")
                    if st.button("▶️ Run Selected Schedule Now", key="run_sched_btn", use_container_width=True):
                        with st.spinner(f"Running schedule `{chosen_sched}`..."):
                            try:
                                run_res = api_request("POST", f"/automation/schedules/{chosen_sched}/run", timeout=30)
                                run_res.raise_for_status()
                                _invalidate_frontend_caches("automation")
                                st.success(f"Schedule `{chosen_sched}` executed.")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Schedule execution failed: {exc}")
            try:
                sr_data = _fetch_automation_cached(API_URL, _auth_cache_key(), "/automation/schedules/runs", 10)
                if sr_data:
                    st.markdown("**Recent Schedule Runs**")
                    render_safe_table(pd.DataFrame(sr_data))
            except Exception:
                pass
