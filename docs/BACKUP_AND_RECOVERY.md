# DataPilot AI — Backup and Recovery Procedures

## Persistent Data Stores

| Store | Docker Volume / Path | Contents |
|---|---|---|
| **DuckDB** | `duckdb_data` (`/app/data/datapilot.duckdb`) | Cleaned user tables, `__raw` backups, `__vN` version snapshots, `_dataset_reports`, `_analysis_history`, `_activity_events`, `_kpi_monitors`, `_scheduled_reports`, `_version_comparisons`. |
| **Raw Uploads** | `/app/data/raw/` | Untouched original uploaded files. |
| **Neo4j** | `neo4j_data` (`/data`) | Business Knowledge Graph (`Dataset`, `Table`, `Column`, `BusinessEntity`, `KPI`) and `:Query` memory. |
| **Redis** | `redis_data` (`/data`) | Ephemeral metadata & report cache (rebuilt automatically on upload). |
| **n8n / Grafana** | `n8n_data`, `grafana_data` | Workflow definitions and Grafana state. |

## Backup Procedure

1. **DuckDB & Raw Files (recommended offline or read-only snapshot):**
   ```powershell
   docker compose stop api
   docker run --rm -v datapilot_duckdb_data:/data -v ${PWD}/backups:/backup alpine tar czf /backup/duckdb_$(Get-Date -Format yyyyMMdd_HHmmss).tar.gz -C /data .
   docker compose start api
   ```
2. **Neo4j Dump:**
   ```powershell
   docker compose stop neo4j
   docker run --rm -v datapilot_neo4j_data:/data -v ${PWD}/backups:/backup neo4j:5.26-community neo4j-admin database dump neo4j --to-path=/backup
   docker compose start neo4j
   ```

## Recovery Procedure

1. Stop `api` and `neo4j`.
2. Restore the `duckdb_data` archive into `/app/data` and `neo4j` dump via `neo4j-admin database load neo4j --from-path=/backup --overwrite-destination=true`.
3. Start the stack (`docker compose up -d`) and verify `GET /health` returns `200 {"status": "healthy"}`.
