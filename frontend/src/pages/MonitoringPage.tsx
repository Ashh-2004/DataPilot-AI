import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CalendarClock,
  Play,
  Plus,
  RefreshCw,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import type {
  ActivityEvent,
  Investigation,
  KPIMonitor,
  ScheduledReport,
  ScheduleRun,
} from "../types/api";
import {
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

export function MonitoringPage() {
  const { datasets, selectedDataset, liveEvents, wsStatus } = useApp();

  const [monitors, setMonitors] = useState<KPIMonitor[]>([]);
  const [investigations, setInvestigations] = useState<Investigation[]>([]);
  const [schedules, setSchedules] = useState<ScheduledReport[]>([]);
  const [runs, setRuns] = useState<ScheduleRun[]>([]);
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [evaluating, setEvaluating] = useState(false);

  const [monTable, setMonTable] = useState(selectedDataset);
  const [monMetric, setMonMetric] = useState("");
  const [monOp, setMonOp] = useState(">");
  const [monThreshold, setMonThreshold] = useState("");
  const [creatingMonitor, setCreatingMonitor] = useState(false);

  const [schedTable, setSchedTable] = useState(selectedDataset);
  const [schedFreq, setSchedFreq] = useState("daily");
  const [schedRecipient, setSchedRecipient] = useState("");
  const [creatingSchedule, setCreatingSchedule] = useState(false);

  useEffect(() => {
    if (selectedDataset) {
      setMonTable((prev) => prev || selectedDataset);
      setSchedTable((prev) => prev || selectedDataset);
    }
  }, [selectedDataset]);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, inv, s, r, ev] = await Promise.all([
        api.listMonitors(),
        api.listInvestigations(30),
        api.listSchedules(),
        api.listScheduleRuns(undefined, 20),
        api.listEvents({ limit: 25 }),
      ]);
      setMonitors(m);
      setInvestigations(inv);
      setSchedules(s);
      setRuns(r);
      setEvents(ev);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Failed to load monitoring data."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleEvaluateMonitors = async () => {
    setEvaluating(true);
    setError(null);
    try {
      await api.evaluateMonitors();
      await loadAll();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Monitor evaluation failed."
      );
    } finally {
      setEvaluating(false);
    }
  };

  const handleCreateMonitor = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!monTable || !monMetric.trim()) return;
    setCreatingMonitor(true);
    setError(null);
    try {
      await api.createMonitor({
        table_name: monTable,
        metric: monMetric.trim(),
        operator: monOp,
        threshold: monThreshold ? Number(monThreshold) : null,
        enabled: true,
      });
      setMonMetric("");
      setMonThreshold("");
      await loadAll();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Failed to create KPI monitor."
      );
    } finally {
      setCreatingMonitor(false);
    }
  };

  const handleCreateSchedule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!schedTable) return;
    setCreatingSchedule(true);
    setError(null);
    try {
      await api.createSchedule({
        table_name: schedTable,
        frequency: schedFreq,
        recipient: schedRecipient.trim(),
        enabled: true,
      });
      setSchedRecipient("");
      await loadAll();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Failed to create schedule."
      );
    } finally {
      setCreatingSchedule(false);
    }
  };

  const mergedEvents = useMemo(() => {
    const map = new Map<string, ActivityEvent>();
    for (const ev of liveEvents) map.set(ev.event_id, ev);
    for (const ev of events) {
      if (!map.has(ev.event_id)) map.set(ev.event_id, ev);
    }
    return Array.from(map.values()).slice(0, 15);
  }, [liveEvents, events]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Monitoring & Automation"
        subtitle="Configure KPI threshold monitors, inspect autonomous anomaly investigations, and run scheduled reports"
        actions={
          <>
            <button
              type="button"
              onClick={handleEvaluateMonitors}
              disabled={evaluating}
              className="inline-flex h-9 items-center gap-1.5 rounded-[7px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
              {evaluating ? "Evaluating" : "Evaluate monitors"}
            </button>
            <button
              type="button"
              onClick={loadAll}
              className="inline-flex h-9 items-center gap-1.5 rounded-[7px] border border-[#F4F1EA]/12 bg-[#14161A] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:text-[#F4F1EA]"
            >
              <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
              Refresh
            </button>
          </>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {loading ? (
        <div className="dp-panel rounded-[10px] p-6">
          <LoadingSkeleton rows={6} />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-7">
            <section className="dp-panel rounded-[10px] p-5">
              <div className="mb-3 flex items-center gap-2">
                <Activity className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
                <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
                  KPI monitors ({monitors.length})
                </h2>
              </div>

              <form
                onSubmit={handleCreateMonitor}
                className="mb-4 grid grid-cols-1 gap-2 rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-3 sm:grid-cols-12"
              >
                <select
                  value={monTable}
                  onChange={(e) => setMonTable(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2 text-[12px] text-[#F4F1EA] sm:col-span-4"
                >
                  <option value="">Table</option>
                  {datasets.map((d) => (
                    <option key={d.table_name} value={d.table_name}>
                      {d.table_name}
                    </option>
                  ))}
                </select>
                <input
                  type="text"
                  value={monMetric}
                  onChange={(e) => setMonMetric(e.target.value)}
                  placeholder="Metric column"
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] sm:col-span-3"
                />
                <select
                  value={monOp}
                  onChange={(e) => setMonOp(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2 font-mono text-[12px] text-[#F4F1EA] sm:col-span-2"
                >
                  <option value=">">&gt;</option>
                  <option value="<">&lt;</option>
                  <option value=">=">&gt;=</option>
                  <option value="<=">&lt;=</option>
                </select>
                <input
                  type="number"
                  step="any"
                  value={monThreshold}
                  onChange={(e) => setMonThreshold(e.target.value)}
                  placeholder="Threshold"
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 font-mono text-[12px] text-[#F4F1EA] placeholder-[#7C7870] sm:col-span-2"
                />
                <button
                  type="submit"
                  disabled={creatingMonitor || !monTable || !monMetric.trim()}
                  className="inline-flex h-8 items-center justify-center rounded-[6px] bg-[#D4A359] text-[#0D0E11] font-semibold transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45 sm:col-span-1"
                  title="Add KPI monitor"
                >
                  <Plus className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </form>

              {monitors.length === 0 ? (
                <div className="dp-sunken rounded-[8px] px-4 py-6 text-center text-[12px] text-[#7C7870]">
                  No KPI monitors configured yet
                </div>
              ) : (
                <div className="space-y-2">
                  {monitors.map((m) => (
                    <div
                      key={m.rule_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] px-3.5 py-2.5"
                    >
                      <div className="font-mono text-[12px] text-[#F4F1EA]">
                        {m.table_name}.{m.metric} {m.operator}{" "}
                        {m.threshold ?? "auto"}
                      </div>
                      <StatusBadge tone={m.enabled ? "success" : "neutral"}>
                        {m.enabled ? "Enabled" : "Paused"}
                      </StatusBadge>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="dp-panel rounded-[10px] p-5">
              <div className="mb-3 flex items-center gap-2">
                <CalendarClock className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
                <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
                  Scheduled reports ({schedules.length})
                </h2>
              </div>

              <form
                onSubmit={handleCreateSchedule}
                className="mb-4 grid grid-cols-1 gap-2 rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-3 sm:grid-cols-12"
              >
                <select
                  value={schedTable}
                  onChange={(e) => setSchedTable(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2 text-[12px] text-[#F4F1EA] sm:col-span-4"
                >
                  <option value="">Table</option>
                  {datasets.map((d) => (
                    <option key={d.table_name} value={d.table_name}>
                      {d.table_name}
                    </option>
                  ))}
                </select>
                <select
                  value={schedFreq}
                  onChange={(e) => setSchedFreq(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2 text-[12px] text-[#F4F1EA] sm:col-span-3"
                >
                  <option value="daily">Daily</option>
                  <option value="weekly">Weekly</option>
                  <option value="monthly">Monthly</option>
                </select>
                <input
                  type="text"
                  value={schedRecipient}
                  onChange={(e) => setSchedRecipient(e.target.value)}
                  placeholder="Recipient or webhook"
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] sm:col-span-4"
                />
                <button
                  type="submit"
                  disabled={creatingSchedule || !schedTable}
                  className="inline-flex h-8 items-center justify-center rounded-[6px] bg-[#D4A359] text-[#0D0E11] font-semibold transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45 sm:col-span-1"
                  title="Add schedule"
                >
                  <Plus className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </form>

              {schedules.length === 0 ? (
                <div className="dp-sunken rounded-[8px] px-4 py-6 text-center text-[12px] text-[#7C7870]">
                  No scheduled reports configured
                </div>
              ) : (
                <div className="space-y-2">
                  {schedules.map((s) => (
                    <div
                      key={s.schedule_id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] px-3.5 py-2.5"
                    >
                      <div>
                        <div className="font-mono text-[12px] font-medium text-[#F4F1EA]">
                          {s.table_name} · {s.frequency}
                        </div>
                        <div className="text-[11px] text-[#7C7870]">
                          {s.recipient || "Local execution"}
                          {s.last_run_at
                            ? ` · Last run: ${new Date(
                                s.last_run_at
                              ).toLocaleString()}`
                            : ""}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await api.runScheduleNow(s.schedule_id);
                            await loadAll();
                          } catch (err) {
                            setError(
                              err instanceof ApiError
                                ? err.detail
                                : "Failed to execute schedule."
                            );
                          }
                        }}
                        className="inline-flex items-center gap-1 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-2.5 py-1 text-[11px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
                      >
                        <Play className="h-3 w-3 text-[#D4A359]" strokeWidth={1.5} />
                        Run now
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {runs.length > 0 && (
                <div className="mt-4 border-t border-[#F4F1EA]/[0.08] pt-3">
                  <div className="mb-2 text-[12px] font-medium text-[#B5B0A6]">
                    Recent schedule runs
                  </div>
                  <div className="space-y-1.5">
                    {runs.slice(0, 5).map((run) => (
                      <div
                        key={run.run_id}
                        className="flex items-center justify-between rounded-[6px] bg-[#0A0B0E] px-3 py-1.5 text-[11px]"
                      >
                        <span className="font-mono text-[#F4F1EA]">
                          {run.table_name}
                        </span>
                        <StatusBadge
                          tone={
                            run.status === "completed" || run.status === "success"
                              ? "success"
                              : "warning"
                          }
                        >
                          {run.status}
                        </StatusBadge>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>

          <div className="space-y-5 lg:col-span-5">
            <section className="dp-panel rounded-[10px] p-5">
              <div className="mb-3 flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-[#D49A45]" strokeWidth={1.5} />
                <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
                  Anomaly investigations ({investigations.length})
                </h2>
              </div>
              {investigations.length === 0 ? (
                <div className="dp-sunken rounded-[8px] px-4 py-6 text-center text-[12px] text-[#7C7870]">
                  No anomaly investigations triggered
                </div>
              ) : (
                <div className="space-y-2.5">
                  {investigations.map((inv) => (
                    <div
                      key={inv.investigation_id}
                      className="rounded-[8px] border border-[#D49A45]/25 bg-[#D49A45]/[0.06] p-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[12px] font-semibold text-[#F4F1EA]">
                          {inv.table_name}.{inv.metric}
                        </span>
                        <StatusBadge tone="warning">{inv.severity}</StatusBadge>
                      </div>
                      <p className="mt-1 text-[12px] text-[#B5B0A6]">
                        {inv.executive_summary || inv.trigger_reason}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="dp-panel rounded-[10px] p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
                  Platform event feed
                </h2>
                <StatusBadge
                  tone={wsStatus === "connected" ? "info" : "neutral"}
                  dot
                >
                  {wsStatus}
                </StatusBadge>
              </div>
              {mergedEvents.length === 0 ? (
                <div className="dp-sunken rounded-[8px] px-4 py-6 text-center text-[12px] text-[#7C7870]">
                  No events recorded
                </div>
              ) : (
                <ul className="max-h-72 space-y-2 overflow-y-auto">
                  {mergedEvents.map((ev) => (
                    <li
                      key={ev.event_id}
                      className="rounded-[6px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] px-3 py-2 text-[12px]"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-medium text-[#F4F1EA]">
                          {ev.title}
                        </span>
                        <span className="font-mono text-[10px] text-[#7C7870]">
                          {ev.severity}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[11px] text-[#B5B0A6]">
                        {ev.message}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
