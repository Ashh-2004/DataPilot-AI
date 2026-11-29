# DataPilot AI — System Architecture

## 1. High-Level Overview

DataPilot AI is a local-first conversational BI and automated dataset analysis platform. It separates **conversational query execution** (a 3-node LangGraph pipeline) from **dataset ingestion & auto-analysis** (a deterministic/optional-LLM pipeline executed as a background job).

```mermaid
flowchart LR
    UI["Streamlit UI\n(app/frontend/streamlit_app.py)"] -->|HTTP /upload, /query, /datasets, /relationships| API["FastAPI Backend\n(app/api/main.py)"]

    subgraph Ingestion["Background Upload & Auto-Analysis"]
        API -->|_run_upload_job| PIPE["AutoAnalysisPipeline\n(app/analysis/pipeline.py)"]
        PIPE --> CLEAN["DataCleaner\n(app/services/cleaning.py)"]
        PIPE --> PROF["DatasetProfiler\n(app/analysis/dataset_profiler.py)"]
        PIPE --> CLF["DatasetClassifier\n(app/analysis/dataset_classifier.py)"]
        PIPE --> APLAN["AnalysisPlanner\n(app/analysis/analysis_planner.py)"]
        PIPE --> ARUN["AnalysisRunner\n(app/analysis/analysis_runner.py)"]
        PIPE --> RBLD["ReportBuilder\n(app/analysis/report_builder.py)"]
        PIPE -->|Metadata & Cache| REDIS[("Redis / MEMORY_CACHE")]
        PIPE -->|Write Table| DUCK[("DuckDB")]
        PIPE -->|Build KG| NEO[("Neo4j")]
        API -->|Detect FKs| RELS["relationship_detector.py"]
    end

    subgraph QueryGraph["LangGraph Query Pipeline (3 Sequential Nodes)"]
        API -->|POST /query| P["PlannerAgent\n(app/agents/planner.py)"]
        P --> E["ExecutorAgent\n(app/agents/executor.py)"]
        E --> A["AnalyzerAgent\n(app/agents/analyzer.py)"]
    end

    P -->|Schema + Cache| DUCK
    P -->|Metadata| REDIS
    P -->|LLM / Rewrite| OLLAMA["Ollama LLM"]
    E -->|Validate & EXPLAIN| GUARD["sql_guardrails.py"]
    E -->|Read-only SQL| DUCK
    E -->|Record Query| NEO
    E -->|Retry SQL| OLLAMA
    A -->|Outlier Detection| ML["AnomalyDetector\n(IsolationForest + SHAP / Z-score)"]
    A -->|Webhook Alert| N8N["n8n Webhook\n(AlertRouter)"]
    A -->|Insights| OLLAMA
```

---

## 2. Module Responsibility Map

| Layer | Module | Responsibility |
|---|---|---|
| **Entrypoints** | `main.py` | Starts `uvicorn` serving `app.api.main:app` on port `8000`. |
| | `app.py` | Root proxy executing `app/frontend/streamlit_app.py` via `runpy`. |
| **API** | `app/api/main.py` | FastAPI app with `lifespan` (`DataPilotApp`), `/query`, async `/upload` + `/jobs/{job_id}`, `/datasets`, `/relationships`, `/reset`, `/health`, `/metrics` (Prometheus). |
| **Frontend** | `app/frontend/streamlit_app.py` | 3-tab Streamlit UI: **Chat Assistant** (`/query`), **Dataset Report** (`/datasets`, `/report`, `/report.html`), **Table Relationships** (`/relationships`). |
| **LangGraph Agents** | `app/agents/state.py` | `PipelineState` `TypedDict` shared across Planner, Executor, and Analyzer. |
| | `app/agents/planner.py` | Rewrites follow-ups, detects overview questions, loads cached metadata, generates & repairs JSON query plans (`sql_hint`, `tables`, `joins`). |
| | `app/agents/executor.py` | Cleans SQL, runs `EXPLAIN` + `sql_guardrails`, executes read-only DuckDB queries with up to `MAX_RETRIES=3` LLM self-correction, checks join row explosion, records query in Neo4j. |
| | `app/agents/analyzer.py` | Runs `AnomalyDetector` + `AlertRouter`, summarizes results or dataset overviews via Ollama with deterministic fallbacks, builds simple chart spec. |
| **MCP / Data Tools** | `app/mcp/duckdb_tool.py` | `DuckDBTool`: owns DuckDB connections, metadata tables (`_cleaning_reports`, `_column_mappings`, `_dataset_reports`, `_table_relationships`), read-only execution, schema profiling, and relationship wrappers. |
| | `app/mcp/neo4j_tool.py` | `Neo4jTool`: extracts entity columns (`_id`, `_code`, `_key`, domain nouns), builds `Table`/`Entity`/`RELATED_TO` graph, records executed queries. |
| **Auto-Analysis** | `app/analysis/pipeline.py` | `AutoAnalysisPipeline`: orchestrates cleaning, profiling, classification, planning, execution, report building, DuckDB table write, Neo4j KG build, and Redis/in-memory caching. |
| | `app/analysis/dataclasses.py` | `ChartSpec`, `AnalysisTask`, `AnalysisResult`, `Report` dataclasses and JSON serialization. |
| | `app/analysis/dataset_profiler.py` | `DatasetProfiler`: column semantic typing (`id`, `datetime`, `boolean`, `numeric`, `text`, `categorical`), summary stats, and `quality_score()`. |
| | `app/analysis/dataset_classifier.py` | `DatasetClassifier`: infers `dataset_type` and semantic column roles via Ollama `/api/generate` or keyword rules. |
| | `app/analysis/analysis_planner.py` | `AnalysisPlanner`: selects universal (11) and domain-specific (8) `AnalysisTask`s from profile + classification. |
| | `app/analysis/analysis_runner.py` | `AnalysisRunner`: executes statistical, correlation, IsolationForest/SHAP outlier, time-trend, cohort, and domain KPI tasks. |
| | `app/analysis/report_builder.py` | `ReportBuilder`: assembles `Report` with key metrics, data limitations, and LLM/fallback executive summary & recommendations. |
| | `app/analysis/analyzers/__init__.py` | Empty placeholder package. |
| **Services** | `app/services/cleaning.py` | `clean_dataset()` using `databroom` with 20% row-drop and 50% column-population safety rails, type inference, `sanitize_table_name()`, and `compute_quality_score_and_issues()`. |
| | `app/services/sql_guardrails.py` | `sqlglot`-based AST validation (`SELECT`/`WITH` only, single statement, forbidden ops, join key & ambiguous column checks, `LIMIT` enforcement up to `50,000`). |
| | `app/services/schema_profile.py` | DuckDB-backed column profiling (`build_schema_profile`, `profile_to_prompt_text`) and Pearson correlations. |
| | `app/services/relationship_detector.py` | Cross-table FK detection using name similarity (`rapidfuzz`), type compatibility, >=90% value overlap, and cardinality inference. |
| | `app/services/domain_classifier.py` | `classify_domain()` via `ChatOllama` + `_fallback_domain_heuristic()` for report/overview domain metadata and 5 suggested questions. |
| | `app/services/report_renderer.py` | `render_report_html()`: self-contained dark-theme HTML report with inline CSS. |
| | `app/services/query_rewriter.py` | `rewrite_followup()`: rewrites context-dependent follow-up questions using recent chat history. |
| **ML & Alerting** | `app/ml/anomaly_detector.py` | `AnomalyDetector`: `IsolationForest` + `shap.TreeExplainer` with pure-NumPy Z-score fallback. |
| | `app/ml/alert_router.py` | `AlertRouter`: posts anomaly payloads to `N8N_WEBHOOK_URL` without failing queries. |
| **Prompts** | `app/prompts/examples.yaml` | 19 few-shot DuckDB SQL examples (aggregates, top-N, dates, multi-table joins) loaded by `ExecutorAgent`. |

---

## 3. Infrastructure & Service Topology (`docker-compose.yml`)

| Service | Image / Build | Port(s) | Role & Dependencies |
|---|---|---|---|
| `api` | `Dockerfile` (`python:3.11-slim`) | `8000` | FastAPI backend; depends on `neo4j` (`service_healthy`) and `ollama` (`service_started`). Missing `redis` in `depends_on`. |
| `frontend` | `Dockerfile` (`python:3.11-slim`) | `8501` | Streamlit client; `API_URL=http://api:8000`; depends on `api`. |
| `neo4j` | `neo4j:5.26-community` | `7474`, `7687` | Knowledge graph & query memory (`neo4j_data`, `neo4j_logs` volumes). |
| `redis` | `redis:7.4-alpine` | — (internal) | Metadata & report cache (`redis_data` volume). |
| `ollama` | `ollama/ollama:0.5.4` | `11434` | Local LLM inference (`ollama_data` volume). |
| `n8n` | `n8nio/n8n:1.74.1` | `5678` | Optional anomaly webhook consumer. |
| `prometheus` | `prom/prometheus:v3.1.0` | `9090` | Scrapes `api:8000/metrics` every 15s via `infra/prometheus.yml`. |
| `grafana` | `grafana/grafana:11.4.0` | `3000` | Metrics visualization; depends on `prometheus`. |
