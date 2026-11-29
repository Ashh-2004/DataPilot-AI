# DataPilot AI — n8n Webhook Workflows & Payloads

## Configuration

Set the following environment variables in `.env`:

```env
N8N_WEBHOOK_URL=http://n8n:5678/webhook/datapilot-anomaly
N8N_WEBHOOK_SECRET=your-shared-secret-here
N8N_WEBHOOK_TIMEOUT_SECONDS=5
N8N_MAX_RETRIES=3
ALERT_DEDUP_WINDOW_SECONDS=300
```

`AlertRouter` sends `X-DataPilot-Webhook-Secret` and `Authorization: Bearer <N8N_WEBHOOK_SECRET>` headers on every request, retries transient failures with exponential backoff, and suppresses duplicate notifications within `ALERT_DEDUP_WINDOW_SECONDS`.

## Workflow Templates

- `infra/n8n/workflows/datapilot_alerts.json` — Routes `critical_kpi`, `anomaly_alert`, and `workflow_failure` notifications to Slack and Email.
- `infra/n8n/workflows/datapilot_scheduled_reports.json` — Delivers `report_delivery` executive summaries for `daily`, `weekly`, and `monthly` schedules.

## Supported `notification_type` Payloads

- `anomaly_alert` / `critical_kpi`: includes `investigation_id`, `table_name`, `metric`, `trigger_reason`, `severity`, `executive_summary`, `recommendations`, `anomalies`.
- `report_delivery`: includes `schedule_id`, `run_id`, `table_name`, `frequency`, `recipient`, `executive_summary`, `recommendations`.
- `workflow_failure`: includes `schedule_id`, `table_name`, `error`.
