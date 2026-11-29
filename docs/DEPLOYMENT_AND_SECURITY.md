# DataPilot AI — Deployment & Security Verification

## Security Controls Implemented

1. **API Authentication & Authorization:**
   - Set `DATAPILOT_API_KEY` (and optionally `DATAPILOT_ADMIN_KEY` for `/reset`) in `.env`.
   - Protected endpoints require `X-API-Key` or `Authorization: Bearer <token>` using constant-time `hmac.compare_digest`.
2. **SQL Guardrails (`app/services/sql_guardrails.py`):**
   - `sqlglot` AST enforcement (`SELECT`/`WITH` only, single statement, `LIMIT` cap, table allowlist, blocklist for `COPY`/`ATTACH`/`read_csv`/`read_parquet`/`getenv`/`duckdb_secrets`).
   - Enforced `QUERY_TIMEOUT_SECONDS = 30` via `connection.interrupt()`.
3. **Upload Validation (`app/services/ingestion.py`):**
   - Extension allowlist, streaming size limit (`MAX_UPLOAD_SIZE_MB`), row/column limits, and raw data preservation in `<table_name>__raw`.
4. **Webhook Security (`app/ml/alert_router.py`):**
   - Authenticates n8n calls with `X-DataPilot-Webhook-Secret` / `Authorization: Bearer`, retries with backoff, and deduplicates alerts.
5. **Container Hardening (`Dockerfile`, `docker-compose.yml`):**
   - Non-root `datapilot` user, `PYTHONDONTWRITEBYTECODE=1`, `api` healthcheck, and `redis` dependency declared.

## Deployment Verification Status

- **Automated Unit & Integration Tests:** Verified locally via `pytest`.
- **Live Docker Compose Production Deployment:** Not yet executed in this local workspace session; run `docker compose up --build -d` and verify `GET /health`, `GET /metrics`, Grafana (`:3000`), and `401` rejection on unauthenticated requests when `DATAPILOT_API_KEY` is set before marking production readiness complete.
