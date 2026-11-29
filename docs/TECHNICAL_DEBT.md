# DataPilot AI — Technical Debt Register

This register catalogs structural debt, duplications, dead code, and hardening items identified during Phase 0. Items are prioritized for Phase 1 stabilization without altering the core architecture.

---

## 1. Security & Reliability Debt

| ID | Severity | Affected Files | Root Cause | Recommended Fix |
|---|---|---|---|---|
| **TD-01** | **Resolved (Phase 3)** | `app/services/sql_guardrails.py` | Blocked `read_csv`, `read_csv_auto`, `read_parquet`, `read_json`, `glob`, `getenv`, `current_setting`, `duckdb_secrets`, `http_get`, and enforced table allowlisting against `table_columns`. |
| **TD-02** | **Resolved (Phase 3)** | `app/mcp/duckdb_tool.py`, `app/services/sql_guardrails.py` | Enforced `QUERY_TIMEOUT_SECONDS` via `threading.Timer(timeout, connection.interrupt)` in `DuckDBTool.execute_read_only()`. |
| **TD-03** | **Resolved (Phase 1)** | `app/api/main.py`, `app/services/ingestion.py` | `/upload` now streams files with `MAX_UPLOAD_SIZE_MB` limit (HTTP 413) and passes the saved disk path directly without double-reading. |
| **TD-04** | **Resolved (Phase 1)** | `app/analysis/pipeline.py`, `app/api/main.py` | `AutoAnalysisPipeline.run()` reuses the shared `Neo4jTool` from `app.state.datapilot` or closes locally created drivers in `finally:`. |
| **TD-05** | **Low** | `app/api/main.py`, `app/mcp/neo4j_tool.py`, `app/mcp/duckdb_tool.py` | Silent `except Exception: pass` blocks mask failures; `POST /query` exposes raw `str(exc)` in HTTP 500 responses. | Log swallowed exceptions at `DEBUG`/`WARNING` level and return sanitized error messages from `/query`. |

---

## 2. Architectural & Code Duplication Debt

| ID | Severity | Affected Files | Root Cause | Recommended Fix |
|---|---|---|---|---|
| **TD-06** | **Resolved (Phase 1)** | `app/api/main.py`, `app/analysis/pipeline.py` | `AutoAnalysisPipeline.run()` now uses `clean_dataset()` and persists `<table_name>__raw`, `_cleaning_reports`, and `_column_mappings` in DuckDB. |
| **TD-07** | **Medium** | `app/agents/planner.py`, `app/analysis/pipeline.py` | Duplicate `_get_redis_client()` implementations; `PlannerAgent` ignores `REDIS_URL`, breaking Redis cache reads in Docker Compose. | Extract a shared `get_redis_client()` utility honoring `REDIS_URL` first, then `REDIS_HOST`/`REDIS_PORT`. |
| **TD-08** | **Medium** | `app/analysis/dataset_classifier.py`, `app/services/domain_classifier.py` | Two separate domain classifiers exist with different output schemas and different Ollama clients (`requests.post` vs. `ChatOllama`). | Consolidate or clearly delineate schema-role inference vs. UI report metadata without duplicate LLM calls. |
| **TD-09** | **Resolved (Phase 1)** | `app/api/main.py`, `app/mcp/duckdb_tool.py`, `app/frontend/streamlit_app.py`, `app/services/ingestion.py` | Consolidated CSV/Excel/Parquet/JSON loading into `app.services.ingestion.load_tabular_file()`. |
| **TD-10** | **Low** | `app/services/cleaning.py`, `app/analysis/dataset_profiler.py` | Three different quality score formulas exist (`compute_quality_score_and_issues`, `DatasetProfiler.quality_score`, `DatasetProfiler.profile`). | Standardize on one canonical quality score calculation and reuse it across cleaning and profiling. |

---

## 3. Bugs, Contract Mismatches & Dead Code

| ID | Severity | Affected Files | Root Cause | Recommended Fix |
|---|---|---|---|---|
| **TD-11** | **Resolved (Phase 6)** | `app/analysis/analysis_runner.py` | Initialized `top_drivers` before the SHAP `try:` block in `outlier_detection()`, preventing `UnboundLocalError` when SHAP falls back. |
| **TD-12** | **Resolved (Phase 5)** | `app/analysis/dataclasses.py`, `app/agents/analyzer.py`, `app/frontend/streamlit_app.py` | `Report.to_dict()` now includes serialized `charts` on `sections`; `recommend_chart_spec()` emits both `chart_type` and `type`, and `render_plotly_chart()` handles both. |
| **TD-13** | **Medium** | `app/services/relationship_detector.py`, `app/frontend/streamlit_app.py` | `detect_relationships()` uses status `"likely"`, while `update_relationship_status()` and `streamlit_app.py` expect `"suggested"`. | Standardize on `"suggested"` across detector, validation, and UI. |
| **TD-14** | **Medium** | `tests/eval/run_eval.py` | Evaluation script checks for HTTP `200` from `/upload` instead of `202` + `/jobs/{job_id}` polling. | Update `run_eval.py` to poll `/jobs/{job_id}` and fetch `/jobs/{job_id}/result`. |
| **TD-15** | **Partially Resolved (Phase 9)** | `docker-compose.yml`, `Dockerfile`, `pyproject.toml`, `requirements.txt` | Added `redis` to `api.depends_on`, added `api` healthcheck, hardened `Dockerfile` with non-root user, and mounted Grafana dashboards. (`pyyaml` / `scipy` manifest sync still pending.) |
| **TD-16** | **Low** | `app/analysis/analyzers/__init__.py`, `app/frontend/streamlit_app.py`, `app/mcp/neo4j_tool.py` | Dead/unused code: empty `analyzers` package, unused `render_auto_report()`, unused `Neo4jTool.context()`. | Remove dead code or integrate `Neo4jTool.context()` in `PlannerAgent` if planned. |
