# DataPilot AI

DataPilot AI is a local-first Business Intelligence and Decision Intelligence platform. It ingests CSV, Excel, JSON, and Parquet datasets into DuckDB, builds a Business Knowledge Graph in Neo4j, runs automated profiling, ML intelligence, and anomaly alerting, and answers natural-language questions through a 3-stage LangGraph pipeline and Streamlit UI.

---

## Architecture

1. **Multi-Agent Query Pipeline (`LangGraph`)**:
   - `PlannerAgent` ([app/agents/planner.py](app/agents/planner.py)): Rewrites follow-ups, loads schema/profile/Neo4j Business Knowledge Graph context, and produces a schema-validated JSON plan.
   - `ExecutorAgent` ([app/agents/executor.py](app/agents/executor.py)): Validates SQL via `sqlglot` AST guardrails ([app/services/sql_guardrails.py](app/services/sql_guardrails.py)), runs read-only DuckDB queries with a 30s timeout and up to 3 self-correction retries.
   - `AnalyzerAgent` ([app/agents/analyzer.py](app/agents/analyzer.py)): Generates grounded insights, chart specifications, anomaly detection (`IsolationForest`/SHAP + Z-score fallback), and optional n8n alerts.
2. **Data & Persistence Layer**:
   - **DuckDB** ([app/mcp/duckdb_tool.py](app/mcp/duckdb_tool.py), [app/services/upload_store.py](app/services/upload_store.py)): Stores cleaned user tables, `<table_name>__raw`, `<table_name>__vN` snapshots, `_dataset_reports`, `_analysis_history`, `_upload_jobs`, `_upload_previews`, `_table_relationships`, `_activity_events`, and `_kpi_monitors`/`_scheduled_reports`.
   - **Neo4j** ([app/mcp/neo4j_tool.py](app/mcp/neo4j_tool.py)): Stores `Dataset`, `Table`, `Column` (PK/FK), `BusinessEntity`, `KPI`, and `JOINABLE_WITH` relationships (with an in-memory mirror fallback when offline).
   - **Redis**: Caches dataset profiles, classifications, samples, and reports via `REDIS_URL` (falls back to `MEMORY_CACHE` when offline).
3. **Observability & Automation**:
   - **Prometheus & Grafana**: Exposes `/metrics` with bounded route-template labels and provisions the `DataPilot AI — Enterprise Operational Overview` dashboard.
   - **n8n**: Receives authenticated webhook payloads from `AlertRouter` ([app/ml/alert_router.py](app/ml/alert_router.py)) when `N8N_WEBHOOK_URL` is configured.

---

## Technology Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn (single-worker), LangGraph, LangChain-Ollama, sqlglot, Pydantic
- **Frontend**: Streamlit, Plotly
- **Data & Graph**: DuckDB, Pandas, PyArrow, Neo4j, Redis
- **ML**: scikit-learn (`IsolationForest`, `Ridge`, `KMeans`, `LogisticRegression`), SHAP
- **Infrastructure**: Docker Compose, Ollama, n8n, Prometheus, Grafana

---

## Prerequisites

- **Docker & Docker Compose** (with ~6 GB RAM allocated to WSL2/Docker for the full 8-service stack)
- **Python 3.11+** (for local development and running `pytest`)

---

## Installation (Local Development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

---

## Environment Configuration

Copy `.env.example` to `.env` and configure values for your environment (never commit `.env`):

| Variable | Purpose | Notes |
|---|---|---|
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | Ollama endpoint & model | Docker Compose overrides `OLLAMA_BASE_URL=http://ollama:11434` for `api`. |
| `DUCKDB_PATH` | DuckDB database file | Docker Compose sets `/app/data/datapilot.duckdb` on `duckdb_data` volume. |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Neo4j Bolt credentials | Change default `datapilot` password before any non-local deployment. |
| `REDIS_URL` | Redis connection string | Used by both `AutoAnalysisPipeline` and `PlannerAgent`. |
| `DATAPILOT_API_KEY` | API key for HTTP & WebSocket endpoints | Recommended for all non-local deployments. |
| `DATAPILOT_ADMIN_KEY` | Admin key for destructive operations | Required for `/reset`, `DELETE /relationships/*`, `DELETE /history/*`. |
| `N8N_WEBHOOK_URL` / `N8N_WEBHOOK_SECRET` | Optional n8n alert webhook | Leave `N8N_WEBHOOK_URL` empty until an n8n workflow is imported and activated. |
| `UPLOAD_PREVIEW_TTL_SECONDS` | Upload preview expiration | Default `3600` seconds. |

---

## Docker Startup & Shutdown

> **Important (Single-Worker DuckDB Restriction):** DuckDB does not support concurrent writers across multiple OS processes. Always run `uvicorn` with a single worker (`--workers 1`, the default in `docker-compose.yml`).

```powershell
# 1. Create local env file
Copy-Item .env.example .env

# 2. Build and start all services (preserving volumes)
docker compose up -d --build

# 3. Pull the configured Ollama model once (if not already in ollama_data volume)
docker compose exec ollama ollama pull llama3.2

# 4. Check container health
docker compose ps
```

To stop services **without** deleting persistent data:
```powershell
docker compose stop
# or `docker compose down` (never use `down -v` in production, as `-v` deletes volumes)
```

---

## Application URLs

| Service | URL |
|---|---|
| **Streamlit UI** | <http://localhost:8501> |
| **FastAPI Docs (OpenAPI)** | <http://localhost:8000/docs> |
| **API Health Check** | <http://localhost:8000/health> |
| **Prometheus Metrics** | <http://localhost:8000/metrics> |
| **Neo4j Browser** | <http://localhost:7474> |
| **n8n UI** | <http://localhost:5678> |
| **Prometheus UI** | <http://localhost:9090> |
| **Frontend UI** | <http://localhost:3001> |
| **Grafana Dashboard** | <http://localhost:3002> |

---

## API Authentication

When `DATAPILOT_API_KEY` is set in `.env`:
- **Public probes**: `GET /health` and `GET /metrics` remain accessible without credentials.
- **Standard endpoints**: Require `X-API-Key: <DATAPILOT_API_KEY>` or `Authorization: Bearer <DATAPILOT_API_KEY>`.
- **WebSocket (`/ws/events`)**: Requires `X-API-Key` / `Authorization: Bearer` header or `?token=` / `?api_key=` query parameter; unauthorized clients are closed with code `1008`.
- **Admin endpoints** (`POST /reset`, `DELETE /relationships/{rel_id}`, `DELETE /history/{analysis_id}`): Require `DATAPILOT_ADMIN_KEY` (returns `403` for non-admin keys).
- **Streamlit UI**: Reads `DATAPILOT_API_KEY` and `DATAPILOT_ADMIN_KEY` server-side and injects `X-API-Key` automatically without exposing secrets to the browser.
- **Important (Streamlit Access Control)**: Streamlit has **no built-in user authentication**. Do **not** expose port `8501` directly as a multi-user or public service; for remote deployments, place Streamlit (and the API) behind an authenticated reverse proxy, VPN, or SSO layer.

---

## Backup, Restore & Data Retention

- **DuckDB Backup**: Stop writes (or stop `api`), then copy the database file from the `duckdb_data` volume:
  ```powershell
  docker compose stop api
  docker run --rm -v datapilot_duckdb_data:/data -v "${PWD}\backups:/backup" alpine cp /data/datapilot.duckdb /backup/datapilot.backup.duckdb
  docker compose start api
  ```
- **DuckDB Restore**: Stop `api`, copy the backup file back into `/data/datapilot.duckdb`, ensure `datapilot:datapilot` ownership, and start `api`.
- **Restart & Interrupted-Job Recovery**: Upload jobs (`_upload_jobs`) and previews (`_upload_previews`) are persisted in DuckDB. On startup, `api` automatically marks any stale `queued`/`running` jobs from an interrupted process as `failed`.
- **n8n Setup & Activation**:
  1. Set a shared `N8N_WEBHOOK_SECRET` in `.env` (propagated to both `api` and `n8n` in Docker Compose; `N8N_WEBHOOK_URL` and `N8N_REPORTS_WEBHOOK_URL` default to the internal `n8n:5678` webhook paths in Compose, and `N8N_SECURE_COOKIE` defaults to `false` for local HTTP).
  2. On `docker compose up`, `n8n` automatically runs `infra/n8n/provision.sh` to import `datapilot_alerts.json` and `datapilot_scheduled_reports.json` into `n8n_data` if not already present (idempotent; existing user-managed workflows and credentials are never overwritten, and workflows remain inactive by default).
  3. Open the local-only n8n UI at `http://localhost:5678`, configure Slack/SMTP credentials on the imported workflows, verify the `Validate Webhook Secret` check, and activate each workflow manually.

---

## Testing

Run the full test suite using the project virtual environment:

```powershell
.\.venv\Scripts\pytest.exe tests/ -v --tb=short
```
