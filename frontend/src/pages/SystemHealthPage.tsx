import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Database,
  HardDrive,
  HeartPulse,
  RefreshCw,
  Server,
  Wifi,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import {
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

function parsePrometheusMetrics(text: string): Record<string, number> {
  const result: Record<string, number> = {};
  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const match = trimmed.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/);
    if (match) {
      const name = match[1];
      const val = Number(match[2]);
      if (!Number.isNaN(val)) {
        result[name] = (result[name] ?? 0) + val;
      }
    }
  }
  return result;
}

export function SystemHealthPage() {
  const { health, healthLoading, refreshHealth, wsStatus, liveEvents } =
    useApp();

  const [metricsRaw, setMetricsRaw] = useState<string>("");
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  const loadMetrics = useCallback(async () => {
    setMetricsLoading(true);
    setMetricsError(null);
    try {
      const text = await api.metricsText();
      setMetricsRaw(text);
    } catch (err) {
      setMetricsError(
        err instanceof ApiError
          ? err.detail
          : "Unable to fetch Prometheus /metrics endpoint."
      );
    } finally {
      setMetricsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadMetrics();
  }, [loadMetrics]);

  const parsedMetrics = useMemo(
    () => parsePrometheusMetrics(metricsRaw),
    [metricsRaw]
  );

  const keyCounters: Array<{ label: string; key: string }> = [
    { label: "Total queries", key: "datapilot_queries_total" },
    { label: "Pipeline errors", key: "datapilot_errors_total" },
    { label: "SQL self-corrections", key: "datapilot_sql_retries_total" },
    { label: "SQL failures", key: "datapilot_sql_failures_total" },
    { label: "Anomalies detected", key: "datapilot_anomalies_detected_total" },
    { label: "Workflow failures", key: "datapilot_workflow_failures_total" },
  ];

  const externalServices: Array<{
    name: string;
    role: string;
    note: string;
  }> = [
    {
      name: "Neo4j",
      role: "Business Knowledge Graph",
      note: "Synced on relationship detection and workspace reset; not directly probed by /health.",
    },
    {
      name: "Ollama",
      role: "Local LLM inference",
      note: "Invoked by Planner, Executor, and Analyzer agents; not directly probed by /health.",
    },
    {
      name: "Redis",
      role: "Cache and broker",
      note: "Configured via docker-compose; not directly probed by /health.",
    },
    {
      name: "n8n",
      role: "Workflow automation",
      note: "External webhook integration; execution failures tracked in Prometheus.",
    },
    {
      name: "Prometheus & Grafana",
      role: "Metrics and dashboards",
      note: "Scrapes /metrics endpoint exposed by FastAPI.",
    },
  ];

  const duckdbOk = health?.checks?.duckdb === "ok";
  const storageOk = health?.checks?.storage === "ok";

  return (
    <div className="space-y-6">
      <PageHeader
        title="System Health"
        subtitle="Real-time service diagnostics from /health, Prometheus /metrics, and WebSocket telemetry"
        actions={
          <button
            type="button"
            onClick={() => {
              refreshHealth();
              loadMetrics();
            }}
            className="inline-flex h-9 items-center gap-1.5 rounded-[7px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
          >
            <RefreshCw className="h-3.5 w-3.5 text-[#B5B0A6]" strokeWidth={1.5} />
            Re-check services
          </button>
        }
      />

      {metricsError && <ErrorBanner message={metricsError} onRetry={loadMetrics} />}

      <section className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="dp-panel rounded-[10px] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-[#F4F1EA]">
              <HeartPulse className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
              FastAPI backend
            </div>
            <StatusBadge
              tone={health?.status === "healthy" ? "success" : "danger"}
              dot
            >
              {healthLoading ? "Checking" : health?.status ?? "Unreachable"}
            </StatusBadge>
          </div>
          <p className="mt-2 text-[12px] text-[#B5B0A6]">
            Primary API gateway and LangGraph orchestration runtime
          </p>
        </div>

        <div className="dp-panel rounded-[10px] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-[#F4F1EA]">
              <Database className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
              DuckDB engine
            </div>
            <StatusBadge tone={duckdbOk ? "success" : "danger"} dot>
              {health?.checks?.duckdb ?? "Unknown"}
            </StatusBadge>
          </div>
          <p className="mt-2 text-[12px] text-[#B5B0A6]">
            Verified via live SELECT 1 probe on /health
          </p>
        </div>

        <div className="dp-panel rounded-[10px] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-[#F4F1EA]">
              <HardDrive className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
              Local storage
            </div>
            <StatusBadge tone={storageOk ? "success" : "danger"} dot>
              {health?.checks?.storage ?? "Unknown"}
            </StatusBadge>
          </div>
          <p className="mt-2 text-[12px] text-[#B5B0A6]">
            Upload jobs and dataset persistence directory check
          </p>
        </div>

        <div className="dp-panel rounded-[10px] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-[#F4F1EA]">
              <Wifi className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
              WebSocket stream
            </div>
            <StatusBadge
              tone={
                wsStatus === "connected"
                  ? "success"
                  : wsStatus === "connecting"
                  ? "info"
                  : "warning"
              }
              dot
            >
              {wsStatus}
            </StatusBadge>
          </div>
          <p className="mt-2 text-[12px] text-[#B5B0A6]">
            Real-time event bus (/ws/events) · {liveEvents.length} buffered
          </p>
        </div>
      </section>

      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="dp-panel rounded-[10px] p-5 lg:col-span-7">
          <div className="mb-3 flex items-center gap-2">
            <Activity className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
            <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
              Prometheus telemetry (/metrics)
            </h2>
          </div>

          {metricsLoading ? (
            <LoadingSkeleton rows={4} />
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {keyCounters.map((c) => {
                const val = parsedMetrics[c.key];
                return (
                  <div key={c.key} className="dp-sunken rounded-[8px] p-3">
                    <div className="text-[11px] text-[#7C7870]">{c.label}</div>
                    <div className="mt-1 tabular-nums font-mono text-[18px] font-semibold text-[#F4F1EA]">
                      {val != null ? val.toLocaleString() : "—"}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="dp-panel rounded-[10px] p-5 lg:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <Server className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
            <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
              Companion stack services
            </h2>
          </div>
          <div className="space-y-2.5">
            {externalServices.map((svc) => (
              <div key={svc.name} className="dp-sunken rounded-[8px] p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[13px] font-medium text-[#F4F1EA]">
                    {svc.name}
                  </span>
                  <StatusBadge tone="neutral">External / Unprobed</StatusBadge>
                </div>
                <div className="mt-0.5 text-[11px] text-[#B5B0A6]">
                  {svc.role}
                </div>
                <p className="mt-1 text-[11px] text-[#7C7870]">{svc.note}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
