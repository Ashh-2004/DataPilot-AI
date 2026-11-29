# DataPilot AI — Project Audit

**Audit Date:** 2026-11-25  
**Scope:** Complete Phase 0 repository inspection, test execution, API contract verification, Docker Compose review, and security/exception-handling audit.  
**Constraint:** Read-only audit; no new features or architectural rewrites performed.

---

## 1. Executive Summary

DataPilot AI is a local-first conversational Business Intelligence and Decision Intelligence platform built on **FastAPI**, **Streamlit**, **LangGraph**, **DuckDB**, **Neo4j**, **Redis**, **Ollama**, and **scikit-learn / SHAP**.

The core query and auto-analysis pipelines are functional and all **56 existing automated tests pass** (`pytest -v`: 56 passed, 10 warnings in 136.53s). However, the codebase exhibits significant **architectural drift** from iterative feature additions:
1. **Two parallel ingestion/cleaning/reporting paths** (`DuckDBTool.load_file` vs. `AutoAnalysisPipeline.run` in `app/api/main.py`), leaving `_cleaning_reports`, `_column_mappings`, and `<table_name>__raw` unpopulated during API uploads.
2. **Duplicated domain classification, quality scoring, file loading, and Redis client logic** across `app/analysis/`, `app/services/`, `app/agents/`, `app/api/`, and `app/frontend/`.
3. **Security & resource-management gaps** in SQL guardrails (unblocked DuckDB file-reading functions, unenforced `QUERY_TIMEOUT_SECONDS`), unclosed `Neo4jTool` driver instances, and unbounded file upload reads.
4. **Contract mismatches** between `Report.to_dict()` / `AnalyzerAgent._chart_spec()` and `streamlit_app.py`, as well as an outdated evaluation script (`tests/eval/run_eval.py`).

---

## 2. Test Execution Results

Executed in `.venv` (`Python 3.12.12`, `pytest 9.2.0`):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

| Test File | Tests | Result | Notes |
|---|---|---|---|
| `tests/test_auto_analysis.py` | 5 | 5 PASSED | Profiler, classifier, planner, pipeline, JSON parsing |
| `tests/test_cleaning.py` | 5 | 5 PASSED | Cleaning, safety rules, fallback cleaner, table name sanitization |
| `tests/test_dataset_report.py` | 7 | 7 PASSED | Schema profile, quality score, domain classifier, report persistence, HTML render |
| `tests/test_file_loaders.py` | 6 | 6 PASSED | CSV, XLSX, Parquet, JSON loaders & `/upload` extension check |
| `tests/test_guardrails.py` | 5 | 5 PASSED | SELECT/WITH, LIMIT capping, DDL/DML block, dangerous commands, multi-statement |
| `tests/test_multi_table_api.py` | 4 | 4 PASSED | Join keys, ambiguous columns, row explosion, multi-file upload & relationships |
| `tests/test_neo4j_kg.py` | 2 | 2 PASSED | Mocked Neo4j KG builder & pipeline integration |
| `tests/test_overview_robustness.py` | 5 | 5 PASSED | Overview intent detection, context formatting, answer validation, timestamp JSON |
| `tests/test_quality_score.py` | 7 | 7 PASSED | Quality score edge cases & mocked Streamlit health UI |
| `tests/test_relationship_detector.py` | 8 | 8 PASSED | Type compatibility, name similarity, overlap threshold, CRUD, performance |
| `tests/test_upload_jobs.py` | 2 | 2 PASSED | 5-table interconnected CSV upload job & 415 rejection |
| **Total** | **56** | **56 PASSED** | **10 warnings** (`starlette` anyio deprecation; `neo4j` unclosed driver destructor) |

*Note:* `tests/eval/run_eval.py` is an end-to-end LLM evaluation harness and was **not** executed; inspection shows it is currently incompatible with the async `202 Accepted` `/upload` contract.

---

## 3. Identified Issues (By Severity)

### Critical / High Severity

#### AUD-01: SQL Guardrails Do Not Block DuckDB File-Reading & System Functions
- **Severity:** High (Security)
- **Affected Files:** `app/services/sql_guardrails.py` (`_FORBIDDEN_NAMES`, `validate_sql`)
- **Root Cause:** `_FORBIDDEN_NAMES` only blocks `copy`, `attach`, `install`, `load`, `pragma`, `export`, `import`, `checkpoint`, `vacuum`, `call`. DuckDB table/scalar functions such as `read_csv`, `read_csv_auto`, `read_parquet`, `read_json`, `read_text`, `glob`, `getenv`, `current_setting`, and `duckdb_secrets` are not blocked, allowing arbitrary local file reads via `SELECT * FROM read_csv_auto(...)`.
- **Recommended Fix:** Add file-system, network, and metadata introspection functions (`read_csv`, `read_csv_auto`, `read_parquet`, `read_json`, `read_json_auto`, `read_ndjson`, `read_text`, `read_blob`, `glob`, `getenv`, `current_setting`, `duckdb_secrets`, `http_get`) to `_FORBIDDEN_NAMES` and verify table references in `FROM`/`JOIN` against `table_columns.keys()` when provided.

#### AUD-02: `QUERY_TIMEOUT_SECONDS` Is Defined and Imported But Never Enforced
- **Severity:** High (Reliability / DoS)
- **Affected Files:** `app/services/sql_guardrails.py` (L22), `app/mcp/duckdb_tool.py` (L25, L168–174)
- **Root Cause:** `QUERY_TIMEOUT_SECONDS = 30` is exported from `sql_guardrails.py` and imported in `duckdb_tool.py`, but `execute_read_only()` executes `connection.execute(validated_sql).fetchdf()` without any timeout or `connection.interrupt()` timer.
- **Recommended Fix:** Wrap `connection.execute(validated_sql)` in a `threading.Timer(QUERY_TIMEOUT_SECONDS, connection.interrupt)` inside `DuckDBTool.execute_read_only()` so runaway queries are cancelled cleanly.

#### AUD-03: Unbounded File Upload Reads Without Size Limits or Magic-Byte Validation
- **Severity:** High (Security / Memory DoS)
- **Affected Files:** `app/api/main.py` (`upload` L488, `_process_single_upload` L204)
- **Root Cause:** `/upload` only checks the filename suffix (`{".csv", ".json", ".xlsx", ".xls", ".parquet"}`) and reads the entire file into memory via `await item.read()`, writes it to `data/upload_jobs/`, and then `_process_single_upload` reads the entire file into memory *again* via `await file.read()` and writes it to `data/raw/`. There is no max upload size limit.
- **Recommended Fix:** Enforce a configurable `MAX_UPLOAD_BYTES` limit while streaming chunks to disk, and pass the already-saved disk path directly into `_process_single_upload` instead of re-reading and re-writing the file.

#### AUD-04: `AutoAnalysisPipeline` Bypasses `DuckDBTool.load_file`, Breaking Column Mapping & Raw Backups
- **Severity:** High (Architectural Inconsistency / Functional Bug)
- **Affected Files:** `app/api/main.py` (`_process_single_upload` L228–232), `app/analysis/pipeline.py` (`run` L104, L167, `_load_into_duckdb` L214–219), `app/mcp/duckdb_tool.py` (`load_file` L190–238), `app/agents/planner.py` (L251)
- **Root Cause:** `_process_single_upload` invokes `AutoAnalysisPipeline.run()`, which calls `DataCleaner.clean()` (discarding `CleaningResult.column_mapping` and `CleaningResult.report`) and writes the cleaned table directly to DuckDB via `_load_into_duckdb()`. Consequently, `<table_name>__raw`, `_cleaning_reports`, and `_column_mappings` are never populated during API uploads. `PlannerAgent._validate_and_repair_plan()` calls `duckdb_tool.get_column_mapping(t)`, which always returns `{}`.
- **Recommended Fix:** Have `AutoAnalysisPipeline` use `clean_dataset()` and persist `_cleaning_reports`, `_column_mappings`, and `<table_name>__raw` (or delegate DuckDB persistence to `DuckDBTool`), unifying the two ingestion paths.

#### AUD-05: `UnboundLocalError` in `outlier_detection` When SHAP Fails
- **Severity:** High (Runtime Bug)
- **Affected Files:** `app/analysis/analysis_runner.py` (L298–333)
- **Root Cause:** `top_drivers` is only assigned inside the `try:` block (L306). If `shap.Explainer` raises an exception, the `except` block logs a message without defining `top_drivers`, causing `UnboundLocalError` on L326 and L332. `AnalysisRunner.run_all` catches this and silently marks the entire `outlier_detection` section as `skipped`.
- **Recommended Fix:** Initialize `top_drivers = ", ".join(num_cols[:2])` before the `try:` block.

---

### Medium Severity

#### AUD-06: `PlannerAgent._get_redis_client` Ignores `REDIS_URL`
- **Severity:** Medium (Docker / Integration)
- **Affected Files:** `app/agents/planner.py` (L271–289), `.env.example` (L7), `docker-compose.yml`
- **Root Cause:** `.env.example` configures `REDIS_URL=redis://redis:6379/0` (and does not set `REDIS_HOST`). `AutoAnalysisPipeline._get_redis_client()` checks `REDIS_URL` first, whereas `PlannerAgent._get_redis_client()` only reads `REDIS_HOST` (default `localhost`) and `REDIS_PORT`. In Docker Compose, `PlannerAgent` fails to reach Redis at `localhost:6379` and falls back to `MEMORY_CACHE`.
- **Recommended Fix:** Extract a shared `get_redis_client()` helper that supports `REDIS_URL` with `REDIS_HOST`/`REDIS_PORT` fallback, and use it in both `AutoAnalysisPipeline` and `PlannerAgent`.

#### AUD-07: `Report.to_dict()` Drops Section Charts; `AnalyzerAgent._chart_spec()` Uses Incompatible Schema
- **Severity:** Medium (API Contract / UI)
- **Affected Files:** `app/analysis/dataclasses.py` (L114–124), `app/agents/analyzer.py` (L445–458), `app/frontend/streamlit_app.py` (L107–151, L445–450, L561–562)
- **Root Cause:**
  1. `Report.to_dict()` serializes `sections` without `"charts"`, so `sec.get("charts", [])` in `streamlit_app.py` L561 is always empty and section-level Plotly charts never render in the Dataset Report tab.
  2. `AnalyzerAgent._chart_spec()` returns `{"type": "bar", "x": ..., "y": ...}` (key `"type"`), while `render_plotly_chart()` in `streamlit_app.py` expects `"chart_type"` and `"data"`. The Chat tab bypasses `render_plotly_chart()` and hardcodes `px.bar()`.
- **Recommended Fix:** Include serialized `charts` in `Report.to_dict()` sections, and align `AnalyzerAgent._chart_spec()` with `render_plotly_chart()` or handle both keys cleanly.

#### AUD-08: Unclosed `Neo4jTool` Driver Instances & Slow Test/Startup Timeaways
- **Severity:** Medium (Resource Leak)
- **Affected Files:** `app/analysis/pipeline.py` (L172–185), `app/mcp/neo4j_tool.py` (L60–61, L186–188)
- **Root Cause:** When `AutoAnalysisPipeline.run()` is called without `neo4j_tool`, it instantiates a new `Neo4jTool` on every upload and never calls `.close()`. This triggers `DeprecationWarning` from `neo4j` driver destructors and leaks connection pools.
- **Recommended Fix:** Reuse the application's `Neo4jTool` instance from `app.state.datapilot.neo4j_tool` in `_process_single_upload`, or close any locally created `Neo4jTool` in a `finally:` block.

#### AUD-09: `docker-compose.yml` Missing `redis` `depends_on` & `pyyaml` Missing from Dependencies
- **Severity:** Medium (Deployment / Packaging)
- **Affected Files:** `docker-compose.yml` (L15–19), `pyproject.toml`, `requirements.txt`, `app/agents/executor.py` (L11), `tests/eval/run_eval.py` (L7)
- **Root Cause:** `docker-compose.yml` defines a `redis` service, but `api` does not list `redis` under `depends_on`. Additionally, `app/agents/executor.py` imports `yaml` (`PyYAML`), which is not declared in `pyproject.toml` or `requirements.txt` (it only works in `.venv` as a transitive dependency), and `scipy==1.15.1` is in `requirements.txt` but missing from `pyproject.toml`.
- **Recommended Fix:** Add `redis` to `api.depends_on` in `docker-compose.yml`, and add `pyyaml` (and `scipy` in `pyproject.toml`) explicitly to both dependency manifests.

#### AUD-10: `tests/eval/run_eval.py` Out of Date With Async `/upload` Endpoint
- **Severity:** Medium (Testing / Tooling)
- **Affected Files:** `tests/eval/run_eval.py` (L85–88)
- **Root Cause:** `run_eval.py` checks `if upload_res.status_code == 200:` after `POST /upload`, whereas `/upload` now returns `202 Accepted` with `job_id`, `status_url`, and `result_url`.
- **Recommended Fix:** Update `run_eval.py` to handle `202` and poll `/jobs/{job_id}` until completion.

#### AUD-11: Relationship Status Vocabulary Mismatch (`"likely"` vs `"suggested"`)
- **Severity:** Medium (API Contract)
- **Affected Files:** `app/services/relationship_detector.py` (L304, L433–435), `app/frontend/streamlit_app.py` (L730, L755)
- **Root Cause:** `detect_relationships()` assigns status `"confirmed"` (`>= 0.80`) or `"likely"` (`< 0.80`), whereas `update_relationship_status()` only allows `("confirmed", "suggested", "rejected")` and `streamlit_app.py` counts `status == "suggested"`.
- **Recommended Fix:** Standardize on `"suggested"` (or `"likely"`) across `detect_relationships()`, `update_relationship_status()`, and `streamlit_app.py`.

---

### Low Severity

#### AUD-12: Duplicated Quality Score Formulas Across Three Locations
- **Severity:** Low (Maintainability)
- **Affected Files:** `app/services/cleaning.py` (`compute_quality_score_and_issues`), `app/analysis/dataset_profiler.py` (`DatasetProfiler.quality_score` and `DatasetProfiler.profile`)
- **Root Cause:** Three separate quality score calculations exist with different weights and rules (e.g., `cleaning.py` uses 25/20/15/15/15/10 weights; `DatasetProfiler.quality_score` uses 0.4/0.3/0.3; `DatasetProfiler.profile` uses `empty_60_cols * 3.0`).
- **Recommended Fix:** Consolidate on a single documented quality-score function or clearly separate "cleaning-stage score" from "profile health score".

#### AUD-13: Silent Exception Swallowing & Raw Exception Exposure in `/query`
- **Severity:** Low (Observability / Security)
- **Affected Files:** `app/mcp/neo4j_tool.py` (L148, L170, L183), `app/mcp/duckdb_tool.py` (L152, L560, L588, L600), `app/api/main.py` (L162)
- **Root Cause:** Multiple `except Exception: pass` blocks hide Neo4j/DuckDB failures without logging, while `POST /query` returns raw `detail=str(exc)` on HTTP 500.
- **Recommended Fix:** Log caught exceptions at `DEBUG`/`WARNING` level and sanitize HTTP 500 error details returned to clients.

#### AUD-14: Dead / Unused Functions & Empty Package
- **Severity:** Low (Dead Code)
- **Affected Files:** `app/analysis/analyzers/__init__.py`, `app/frontend/streamlit_app.py` (`render_auto_report` L214–267), `app/mcp/neo4j_tool.py` (`context` L173–184)
- **Root Cause:** `analyzers/` contains no analyzer modules; `render_auto_report()` in `streamlit_app.py` is superseded by inline rendering in `tab_report`; `Neo4jTool.context()` is never called by agents.
- **Recommended Fix:** Either wire `Neo4jTool.context()` into `PlannerAgent` or remove unused stubs during stabilization.
