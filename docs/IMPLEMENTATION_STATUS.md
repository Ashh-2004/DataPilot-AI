# DataPilot AI — Implementation Status

**Last Verified:** 2026-11-25 (backed by direct code inspection and `pytest -v` execution of 56 tests).

---

## 1. Feature & Component Status Matrix

| Component | Status | Verification | Notes / Gaps |
|---|---|---|---|
| **FastAPI Backend (`app/api/main.py`)** | Implemented | Tested (`TestClient`) | Async `/upload` (`202`) + `/jobs/{job_id}` polling works; job registry is in-memory only. |
| **Interactive Dashboard & Drill-Down (`app/services/dashboard.py`)** | Implemented | Unit & API-tested (Phase 5) | Auto chart-type recommendation (`line`, `bar`, `pie`, `scatter`, `histogram`), KPI cards, date/categorical filters, `POST /query/drilldown` (`Region -> Category -> Product`), CSV & HTML chart export. |
| **Streamlit UI (`app/frontend/streamlit_app.py`)** | Implemented | Partial (unit mock) | 5 tabs: Chat Assistant, Interactive Dashboard, Dataset Report, Table Relationships, Analysis History; preview/approve sidebar flow. |
| **LangGraph 3-Node Pipeline** | Implemented | Code inspected | `PlannerAgent -> ExecutorAgent -> AnalyzerAgent` compiled in `DataPilotApp`. |
| **PlannerAgent (`app/agents/planner.py`)** | Implemented | Unit & Integration-tested (Phase 3) | Intent classification, ambiguity detection, KPI identification, Business KG context retrieval, multi-table JOIN & time-comparison planning. |
| **ExecutorAgent (`app/agents/executor.py`)** | Implemented | Unit & Integration-tested (Phase 3) | `sqlglot` validation, read-only DuckDB execution with `QUERY_TIMEOUT_SECONDS`, `MAX_RETRIES=3` self-correction, timing/audit logging. |
| **AnalyzerAgent (`app/agents/analyzer.py`)** | Implemented | Unit & Integration-tested (Phase 3) | Result-grounded numerical insights, trend interpretation, limitations, recommendations, follow-ups, and `sqlglot`-backed `sql_explanation`. |
| **SQL Guardrails (`app/services/sql_guardrails.py`)** | Implemented | Unit-tested (Phase 3) | `sqlglot` AST checks, DuckDB file/env function blocklist, table allowlist, join key & ambiguous column checks, `LIMIT` cap, and query timeout. |
| **Data Cleaning (`app/services/cleaning.py`)** | Implemented | Unit-tested (Phase 1) | `databroom` + safety rails + type inference + `audit_trail` + `raw_vs_clean` comparison + actionable `suggestions`. |
| **Unified Ingestion (`app/services/ingestion.py`)** | Implemented | Unit & API-tested (Phase 1) | CSV encoding/delimiter detection, Excel multi-sheet support, JSON/NDJSON & Parquet validation, size/row/col limits. |
| **Upload Preview & Approval (`/upload/preview`, `/approve`)** | Implemented | API-tested (Phase 1) | Previews raw vs clean diff and audit trail before committing to DuckDB (`<table_name>__raw` + cleaned table). |
| **Auto-Analysis Pipeline (`app/analysis/`)** | Implemented | Unit-tested (5 tests) | End-to-end profiling, classification, planning, execution, and reporting work. `outlier_detection` has `UnboundLocalError` if SHAP fails; `Report.to_dict()` omits section `charts`. |
| **DuckDB Tool (`app/mcp/duckdb_tool.py`)** | Implemented | Unit & API-tested | Metadata tables, caching, on-demand report generation, and read-only execution work. `load_file()` is bypassed by `/upload`. |
| **Relationship Detector (`app/services/relationship_detector.py`)** | Implemented | Unit & API-tested (10+ tests) | Name similarity, type compatibility, >=90% overlap, cardinality, and CRUD endpoints work. Minor status naming mismatch (`"likely"` vs `"suggested"`). |
| **Neo4j Knowledge Graph (`app/mcp/neo4j_tool.py`)** | Implemented | Unit & Integration-tested (Phase 2) | Explicit `Dataset`, `Table`, `Column` (PK/FK), `BusinessEntity`, `KPI`, `REFERENCES`, `JOINABLE_WITH` graph; `PlannerAgent` retrieves KG context; `:Query` kept separate; sync/delete/reset wired. |
| **Redis Caching** | Partial | Code inspected | Optional with `MEMORY_CACHE` fallback; `PlannerAgent` ignores `REDIS_URL` so Docker Compose Redis is bypassed on reads. |
| **ML Intelligence & Root Cause (`app/ml/`)** | Implemented | Unit & API-tested (Phase 6) | `AnomalyDetector` (IsolationForest/SHAP + Z-score), `TimeSeriesForecaster` (chronological holdout MAE/RMSE/MAPE), `CustomerSegmenter` (StandardScaler + KMeans silhouette), `ChurnPredictor` (leakage-safe Pipeline), `RootCauseAnalyzer` (dimensional decomposition + correlation), and `POST /ml/analyze`. |
| **HTML & JSON Reports (`app/services/report_renderer.py`)** | Implemented | Unit-tested | Self-contained dark-theme HTML report and JSON download work. |
| **Persistent Analysis History (`_analysis_history`)** | Implemented | API & Restart-tested (Phase 4) | DuckDB-persisted analysis history (`POST/GET/DELETE /history`, `GET /history/search`), auto-saved on `/query`, and UI **Analysis History** tab in Streamlit. |
| **Real-Time Monitoring & Activity Feed (`app/services/events.py`)** | Implemented | API & WebSocket-tested (Phase 7) | `ActivityEvent`, `LocalEventBus` (DuckDB `_activity_events`), `DatasetChangeMonitor` polling, `WS /ws/events`, `/events*`, `/datasets/{name}/records`, and Streamlit live feed (`@st.fragment` + WebSocket). |
| **Autonomous Monitoring & n8n Automation (`app/services/automation.py`)** | Implemented | API & Scheduler-tested (Phase 8) | KPI monitors (threshold, pct-change, anomaly), `AutonomousInvestigator`, `AlertRouter` (auth headers, exponential-backoff retry, deduplication), daily/weekly/monthly scheduled reports, and n8n workflow templates in `infra/n8n/workflows/`. |
| **Dataset Version Comparison (`app/services/versioning.py`)** | Implemented | API-tested (Phase 9) | Versioned snapshots (`__vN`), `GET /datasets/{name}/versions`, key-based `GET /datasets/{name}/compare`, and persisted `_version_comparisons`. |
| **Observability (`Prometheus` / `Grafana`)** | Implemented | Metrics & Config-tested (Phase 9) | Extended Prometheus counters/histograms/gauges, HTTP request/error middleware, deep `/health` check, and provisioned Grafana dashboard (`infra/grafana/dashboards/datapilot_overview.json`). |
| **Eval Harness (`tests/eval/run_eval.py`)** | Broken / Outdated | Code inspected | Expects HTTP `200` from `/upload` instead of `202` + job polling. |

---

## 2. API Contract Verification (Frontend ↔ Backend)

| Endpoint | Method | Backend Behavior (`app/api/main.py`) | Frontend Usage (`streamlit_app.py`) | Contract Status |
|---|---|---|---|---|
| `/metrics` | `GET` | Returns Prometheus text (`200`) | Used as sidebar health check (`API_URL/metrics`) | **Match** |
| `/upload` | `POST` | Accepts `file` or `files`, returns `202` + `job_id`, `status_url`, `result_url` | Sends `file` (single) or `files` (multi), polls `job_id` | **Match** (`run_eval.py` broken) |
| `/jobs/{job_id}` | `GET` | Returns job status, `stage`, `completed_files`, `total_files` | Polls every 1s up to 600s | **Match** |
| `/jobs/{job_id}/result` | `GET` | Returns completed upload payload (`409` if not completed) | Fetches result on `status == "completed"` | **Match** |
| `/query` | `POST` | Accepts `{question, history}`, returns `PipelineState` JSON | Sends last 8 messages, renders `answer`, `results`, `chart`, `key_insights` | **Partial** (`chart` key mismatch) |
| `/datasets` | `GET` | Returns list of dataset summaries | Populates Dataset Report & Custom Relationship dropdowns | **Match** |
| `/datasets/{name}/report` | `GET` | Returns JSON report (or on-demand fallback) | Renders Dataset Report tab | **Partial** (`sections[].charts` omitted) |
| `/datasets/{name}/report.html` | `GET` | Returns self-contained HTML report | Downloads HTML report (with client-side fallback) | **Match** |
| `/relationships` | `GET` | Lists relationships (optional `?status=`) | Displays relationships & counts | **Partial** (`"likely"` vs `"suggested"`) |
| `/relationships/detect` | `POST` | Runs FK detection & persists | Triggered by "Re-Scan Relationships" button | **Match** |
| `/relationships` | `POST` | Saves custom `RelationshipModel` | Triggered by "Save Relationship" form | **Match** |
| `/relationships/{rel_id}/confirm` | `POST` | Sets status `"confirmed"` | Triggered by "✅ Confirm" button | **Match** |
| `/relationships/{rel_id}/reject` | `POST` | Sets status `"rejected"` | Triggered by "❌ Reject" button | **Match** |
| `/relationships/{rel_id}` | `DELETE` | Deletes relationship | Triggered by "🗑️ Delete" button | **Match** |
| `/reset` | `POST` | Drops user tables & clears metadata tables | Triggered by "🗑️ Reset Database" button | **Match** |
| `/health` | `GET` | Returns `{"status": "healthy"}` | Not used by Streamlit; used by `run_eval.py` | **Match** |
