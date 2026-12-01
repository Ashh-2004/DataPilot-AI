import { useCallback, useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
  BarChart2,
  Database,
  MessageSquare,
  Upload,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import {
  staggerContainerVariants,
  staggerItemVariants,
  transitionStandard,
} from "../lib/motion";
import type {
  ActivityEvent,
  AnalysisHistoryItem,
  DatasetReport,
  DrilldownResponse,
  Investigation,
  KPIMonitor,
} from "../types/api";
import { SmartChart } from "../components/charts/SmartChart";
import { DataPilotCore } from "../components/ui/DataPilotCore";
import {
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  StatusBadge,
} from "../components/ui/StateViews";

export function OverviewPage() {
  const {
    datasets,
    datasetsLoading,
    datasetsError,
    selectedDataset,
    setSelectedDataset,
    setActiveWorkspace,
    askQuestionInWorkspace,
    openRestoredAnalysis,
    openInAnalysis,
    health,
    wsStatus,
    liveEvents,
    refreshDatasets,
    setSettingsOpen,
  } = useApp();

  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [monitors, setMonitors] = useState<KPIMonitor[]>([]);
  const [investigations, setInvestigations] = useState<Investigation[]>([]);
  const [loadingFeed, setLoadingFeed] = useState(true);
  const [feedError, setFeedError] = useState<string | null>(null);

  // Active dataset report + live drilldown visualization (gated by reportTable to avoid stale column race)
  const [activeReport, setActiveReport] = useState<DatasetReport | null>(null);
  const [reportTable, setReportTable] = useState<string>("");
  const [groupBy, setGroupBy] = useState<string>("");
  const [metricCol, setMetricCol] = useState<string>("");
  const [drilldown, setDrilldown] = useState<DrilldownResponse | null>(null);
  const [drillLoading, setDrillLoading] = useState(false);
  const [drillError, setDrillError] = useState<string | null>(null);

  const [quickQuestion, setQuickQuestion] = useState("");

  const loadOverviewData = useCallback(async () => {
    setLoadingFeed(true);
    setFeedError(null);
    try {
      const [histRes, evRes, monRes, invRes] = await Promise.allSettled([
        api.listHistory({ limit: 6 }),
        api.listEvents({ limit: 8 }),
        api.listMonitors(),
        api.listInvestigations(5),
      ]);

      if (histRes.status === "fulfilled") setHistory(histRes.value);
      if (evRes.status === "fulfilled") setEvents(evRes.value);
      if (monRes.status === "fulfilled") setMonitors(monRes.value);
      if (invRes.status === "fulfilled") setInvestigations(invRes.value);
    } catch (err) {
      setFeedError(
        err instanceof ApiError ? err.detail : "Failed to load activity feed."
      );
    } finally {
      setLoadingFeed(false);
    }
  }, []);

  useEffect(() => {
    loadOverviewData();
  }, [loadOverviewData]);

  useEffect(() => {
    if (!selectedDataset) {
      setActiveReport(null);
      setReportTable("");
      setDrilldown(null);
      setGroupBy("");
      setMetricCol("");
      return;
    }
    let cancelled = false;
    setDrillLoading(true);
    api
      .getDatasetReport(selectedDataset)
      .then((rep) => {
        if (cancelled) return;
        setActiveReport(rep);
        const cols = rep.profile?.columns || [];
        const isNum = (t: string) =>
          /int|double|float|decimal|numeric|real|bigint/i.test(t);
        const isDim = (c: {
          type?: string;
          logical_type?: string;
          is_primary_key_candidate?: boolean;
        }) =>
          !c.is_primary_key_candidate &&
          (c.logical_type === "categorical" ||
            c.logical_type === "datetime" ||
            /varchar|text|string|date|time/i.test(c.type || ""));

        const dims = cols.filter(isDim);
        const nums = cols.filter(
          (c) =>
            c.logical_type === "numeric" || isNum(c.type || c.dtype || "")
        );

        setGroupBy(dims[0]?.name || cols[0]?.name || "");
        setMetricCol(nums[0]?.name || "");
        setReportTable(selectedDataset);
      })
      .catch(() => {
        if (!cancelled) {
          setActiveReport(null);
          setReportTable(selectedDataset);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDataset]);

  const fetchOverviewChart = useCallback(async () => {
    if (!selectedDataset || reportTable !== selectedDataset) return;
    setDrillLoading(true);
    setDrillError(null);
    try {
      const res = await api.drilldown({
        table_name: selectedDataset,
        filters: {},
        group_by: groupBy || null,
        metric_col: metricCol || null,
        limit: 25,
      });
      setDrilldown(res);
    } catch (err) {
      setDrillError(
        err instanceof ApiError ? err.detail : "Failed to load analytical view."
      );
      setDrilldown(null);
    } finally {
      setDrillLoading(false);
    }
  }, [selectedDataset, reportTable, groupBy, metricCol]);

  useEffect(() => {
    if (selectedDataset && reportTable === selectedDataset) {
      fetchOverviewChart();
    }
  }, [selectedDataset, reportTable, fetchOverviewChart]);

  const totalRows = useMemo(
    () => datasets.reduce((sum, d) => sum + (d.rows_clean || 0), 0),
    [datasets]
  );

  const avgCleanScore = useMemo(() => {
    if (datasets.length === 0) return null;
    const sum = datasets.reduce((acc, d) => acc + (d.clean_score || 0), 0);
    return Math.round(sum / datasets.length);
  }, [datasets]);

  const primaryKpi = useMemo(() => {
    if (!drilldown?.kpi_cards?.length) return null;
    return drilldown.kpi_cards[2] || drilldown.kpi_cards[0];
  }, [drilldown]);

  const mergedEvents = useMemo(() => {
    const map = new Map<string, ActivityEvent>();
    for (const ev of liveEvents) map.set(ev.event_id, ev);
    for (const ev of events) {
      if (!map.has(ev.event_id)) map.set(ev.event_id, ev);
    }
    return Array.from(map.values())
      .sort(
        (a, b) =>
          new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
      )
      .slice(0, 6);
  }, [liveEvents, events]);

  const suggestedQuestions = useMemo(() => {
    if (activeReport?.domain?.suggested_questions?.length) {
      return activeReport.domain.suggested_questions.slice(0, 3);
    }
    if (selectedDataset) {
      return [
        `Summarize key patterns and distributions in ${selectedDataset}`,
        `Identify anomalies or outliers in ${selectedDataset}`,
      ];
    }
    return [];
  }, [activeReport, selectedDataset]);

  const recentInsights = useMemo(() => {
    const items: Array<{
      question: string;
      insight: string;
      item: AnalysisHistoryItem;
    }> = [];
    for (const h of history) {
      if (h.key_insights && h.key_insights.length > 0) {
        items.push({
          question: h.question,
          insight: h.key_insights[0],
          item: h,
        });
      } else if (h.answer) {
        items.push({ question: h.question, insight: h.answer, item: h });
      }
      if (items.length >= 4) break;
    }
    return items;
  }, [history]);

  const columns = activeReport?.profile?.columns || [];

  return (
    <motion.div
      variants={staggerContainerVariants}
      initial="initial"
      animate="animate"
      className="space-y-10 pb-6"
    >
      {(datasetsError || feedError) && (
        <div className="space-y-2.5">
          <ErrorBanner
            message={datasetsError || feedError || ""}
            onRetry={() => {
              refreshDatasets();
              loadOverviewData();
            }}
          />
          {datasetsError?.includes("Authentication required") && (
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="rounded-[7px] bg-[#D4A359] px-3.5 py-1.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90"
            >
              Configure API Key
            </button>
          )}
        </div>
      )}

      {/* Editorial Header */}
      <motion.header
        variants={staggerItemVariants}
        className="flex flex-col gap-5 border-b border-[#F4F1EA]/[0.08] pb-6 sm:flex-row sm:items-end sm:justify-between"
      >
        <div>
          <div className="text-[12px] font-medium text-[#D4A359]">
            Decision Intelligence Workspace
          </div>
          <h1 className="mt-1 font-display text-[30px] font-semibold tracking-tight text-[#F4F1EA]">
            Overview
          </h1>
          <p className="mt-1.5 text-[14px] text-[#B5B0A6]">
            {selectedDataset
              ? `Monitoring ${datasets.length} DuckDB dataset${
                  datasets.length === 1 ? "" : "s"
                } · Active focus: ${selectedDataset}`
              : "Connect a dataset to inspect distributions, ask questions, and monitor anomalies"}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setActiveWorkspace("data")}
            className="inline-flex h-9 items-center gap-2 rounded-[7px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
          >
            <Upload className="h-3.5 w-3.5 text-[#B5B0A6]" strokeWidth={1.5} />
            Upload dataset
          </button>
          <button
            type="button"
            onClick={() => setActiveWorkspace("ask")}
            className="inline-flex h-9 items-center gap-2 rounded-[7px] bg-[#D4A359] px-4 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90"
          >
            <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.5} />
            Open AI Analyst
          </button>
        </div>
      </motion.header>

      {/* Band 1: Unified KPI & Health Ribbon */}
      <motion.section
        variants={staggerItemVariants}
        aria-label="Workspace KPIs and health"
        className="grid grid-cols-2 divide-y divide-[#F4F1EA]/[0.08] border-b border-[#F4F1EA]/[0.08] pb-7 sm:grid-cols-4 sm:divide-x sm:divide-y-0"
      >
        <div className="py-2 pr-4 sm:py-0">
          <div className="text-[12px] text-[#7C7870]">Indexed datasets</div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="tabular-nums font-mono text-[28px] font-semibold leading-none text-[#F4F1EA]">
              {datasetsLoading ? "—" : datasets.length}
            </span>
            <span className="tabular-nums font-mono text-[12px] text-[#B5B0A6]">
              {totalRows.toLocaleString()} rows
            </span>
          </div>
        </div>

        <div className="py-2 sm:px-6 sm:py-0">
          <div className="text-[12px] text-[#7C7870]">Data quality</div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="tabular-nums font-mono text-[28px] font-semibold leading-none text-[#F4F1EA]">
              {avgCleanScore != null ? `${avgCleanScore}%` : "—"}
            </span>
            {activeReport?.quality_health && (
              <span className="tabular-nums font-mono text-[12px] text-[#4CA87A]">
                {(activeReport.quality_health.missing_pct ?? 0).toFixed(1)}% missing
              </span>
            )}
          </div>
        </div>

        <div className="py-2 pr-4 sm:px-6 sm:py-0">
          <div className="text-[12px] text-[#7C7870]">
            {primaryKpi
              ? primaryKpi.label || primaryKpi.title || primaryKpi.name
              : "Active table rows"}
          </div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="tabular-nums font-mono text-[28px] font-semibold leading-none text-[#F4F1EA]">
              {primaryKpi
                ? String(primaryKpi.value)
                : activeReport?.rows_clean != null
                ? activeReport.rows_clean.toLocaleString()
                : "—"}
            </span>
            {selectedDataset && (
              <span className="truncate font-mono text-[12px] text-[#B5B0A6]">
                {selectedDataset}
              </span>
            )}
          </div>
        </div>

        <div className="py-2 sm:pl-6 sm:py-0">
          <div className="text-[12px] text-[#7C7870]">Monitors &amp; engine</div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="tabular-nums font-mono text-[28px] font-semibold leading-none text-[#F4F1EA]">
              {monitors.length}
            </span>
            <span className="text-[12px] text-[#B5B0A6]">
              {investigations.length > 0
                ? `${investigations.length} alert${
                    investigations.length === 1 ? "" : "s"
                  }`
                : `DuckDB ${health?.checks?.duckdb ?? "checking"}`}
            </span>
          </div>
        </div>
      </motion.section>

      {/* Band 2: Asymmetric Featured Analytical Signal (8 cols) + AI Analyst Copilot (4 cols) */}
      <motion.section
        variants={staggerItemVariants}
        className="grid grid-cols-1 gap-8 lg:grid-cols-12"
      >
        {/* Prominent Analytical Visualization */}
        <div className="lg:col-span-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-[18px] font-semibold text-[#F4F1EA]">
                {selectedDataset
                  ? `Signal breakdown — ${selectedDataset}`
                  : "Analytical signal"}
              </h2>
              <p className="text-[12px] text-[#7C7870]">
                Live DuckDB aggregation via /query/drilldown
              </p>
            </div>

            {selectedDataset && columns.length > 0 && (
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="Group by dimension"
                  value={groupBy}
                  onChange={(e) => setGroupBy(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] focus:border-[#D4A359] focus:outline-none"
                >
                  <option value="">Raw rows</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      By {c.name}
                    </option>
                  ))}
                </select>

                <select
                  aria-label="Metric column"
                  value={metricCol}
                  onChange={(e) => setMetricCol(e.target.value)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] focus:border-[#D4A359] focus:outline-none"
                >
                  <option value="">Count</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={() =>
                    openInAnalysis(selectedDataset, metricCol || undefined)
                  }
                  className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-3 text-[11px] font-medium text-[#B5B0A6] transition-colors hover:text-[#F4F1EA]"
                >
                  <BarChart2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                  Open in Analysis
                </button>
              </div>
            )}
          </div>

          {drillError && (
            <div className="mb-3">
              <ErrorBanner message={drillError} onRetry={fetchOverviewChart} />
            </div>
          )}

          {datasetsLoading || drillLoading ? (
            <div className="dp-panel rounded-[12px] p-6">
              <LoadingSkeleton rows={6} />
            </div>
          ) : !selectedDataset || datasets.length === 0 ? (
            <EmptyState
              icon={<Database className="h-5 w-5" strokeWidth={1.5} />}
              title="No dataset selected"
              description="Upload a CSV, Excel, JSON, or Parquet file to visualize live aggregations and distributions."
              action={
                <button
                  type="button"
                  onClick={() => setActiveWorkspace("data")}
                  className="rounded-[7px] bg-[#D4A359] px-4 py-2 text-[12px] font-semibold text-[#0D0E11] hover:bg-[#D4A359]/90"
                >
                  Upload dataset
                </button>
              }
            />
          ) : drilldown && drilldown.results.length > 0 ? (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={transitionStandard}
            >
              <SmartChart
                spec={drilldown.chart}
                rows={drilldown.results}
                columns={drilldown.columns}
                height={330}
              />
            </motion.div>
          ) : (
            <div className="dp-sunken rounded-[10px] px-4 py-12 text-center text-[13px] text-[#7C7870]">
              No aggregatable rows returned for this selection.
            </div>
          )}
        </div>

        {/* AI Analyst Copilot Entry */}
        <div className="lg:col-span-4">
          <div className="dp-glass flex h-full flex-col justify-between rounded-[12px] p-5">
            <div>
              <div className="flex items-center gap-3.5">
                <DataPilotCore size="md" state="idle" className="shrink-0" />
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-[#D4A359]">
                    AI Analyst Copilot
                  </div>
                  <h2 className="font-display text-[17px] font-semibold text-[#F4F1EA]">
                    Ask DataPilot
                  </h2>
                  <p className="text-[12px] text-[#B5B0A6]">
                    Planner → Executor → Analyzer
                  </p>
                </div>
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!quickQuestion.trim()) return;
                  askQuestionInWorkspace(
                    quickQuestion.trim(),
                    selectedDataset || undefined
                  );
                }}
                className="mt-5 flex gap-2"
              >
                <input
                  type="text"
                  value={quickQuestion}
                  onChange={(e) => setQuickQuestion(e.target.value)}
                  placeholder={
                    selectedDataset
                      ? `Ask about ${selectedDataset}`
                      : "Ask a question about your data"
                  }
                  className="h-9 flex-1 rounded-[7px] border border-[#F4F1EA]/12 bg-[#0D0E11]/80 px-3 text-[13px] text-[#F4F1EA] placeholder-[#7C7870] transition-colors focus:border-[#D4A359] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={!quickQuestion.trim()}
                  aria-label="Submit question to AI Analyst"
                  className="inline-flex h-9 items-center gap-1.5 rounded-[7px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45"
                >
                  <span>Ask</span>
                  <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
              </form>

              {suggestedQuestions.length > 0 && (
                <div className="mt-5 space-y-1.5 border-t border-[#F4F1EA]/[0.08] pt-4">
                  <div className="text-[11px] font-medium text-[#7C7870]">
                    Suggested for {selectedDataset}
                  </div>
                  {suggestedQuestions.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() =>
                        askQuestionInWorkspace(q, selectedDataset || undefined)
                      }
                      className="flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-2 text-left text-[12px] text-[#B5B0A6] transition-colors hover:bg-[#F4F1EA]/[0.05] hover:text-[#F4F1EA]"
                    >
                      <span className="truncate">{q}</span>
                      <ArrowRight
                        className="h-3 w-3 shrink-0 text-[#7C7870]"
                        strokeWidth={1.5}
                      />
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setActiveWorkspace("ask")}
              className="mt-5 flex w-full items-center justify-between rounded-[7px] border border-[#F4F1EA]/10 bg-[#0A0B0E]/80 px-3 py-2 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA]"
            >
              <span>Open full Ask Data workspace</span>
              <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
          </div>
        </div>
      </motion.section>

      {/* Band 3: Open Ledger — Dataset Inventory (7 cols) + Attention & Insights (5 cols) */}
      <motion.section
        variants={staggerItemVariants}
        className="grid grid-cols-1 gap-8 border-t border-[#F4F1EA]/[0.08] pt-8 lg:grid-cols-12"
      >
        <div className="lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-display text-[17px] font-semibold text-[#F4F1EA]">
              Dataset inventory
            </h2>
            <button
              type="button"
              onClick={() => setActiveWorkspace("data")}
              className="text-[12px] font-medium text-[#D4A359] hover:underline"
            >
              Manage datasets
            </button>
          </div>

          {datasetsLoading ? (
            <LoadingSkeleton rows={4} />
          ) : datasets.length === 0 ? (
            <p className="text-[13px] text-[#7C7870]">
              No datasets ingested yet.
            </p>
          ) : (
            <div className="divide-y divide-[#F4F1EA]/[0.07] border-y border-[#F4F1EA]/[0.08]">
              {datasets.slice(0, 6).map((ds) => {
                const isSelected = ds.table_name === selectedDataset;
                return (
                  <div
                    key={ds.table_name}
                    className={`flex flex-wrap items-center justify-between gap-3 py-3 transition-colors ${
                      isSelected ? "bg-[#14161A]/80 px-3 -mx-3 rounded-[6px]" : ""
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setSelectedDataset(ds.table_name)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="flex items-center gap-2.5">
                        <span
                          aria-hidden="true"
                          className={`h-1.5 w-1.5 rounded-full ${
                            isSelected ? "bg-[#D4A359]" : "bg-[#7C7870]/50"
                          }`}
                        />
                        <span className="truncate font-mono text-[13px] font-medium text-[#F4F1EA]">
                          {ds.table_name}
                        </span>
                        <span className="font-mono text-[11px] text-[#7C7870]">
                          v{ds.version}
                        </span>
                        {ds.domain && (
                          <span className="text-[11px] text-[#B5B0A6]">
                            · {ds.domain}
                          </span>
                        )}
                      </div>
                    </button>

                    <div className="flex items-center gap-4">
                      <span className="tabular-nums font-mono text-[12px] text-[#B5B0A6]">
                        {ds.rows_clean.toLocaleString()} rows
                      </span>
                      <span className="tabular-nums font-mono text-[12px] text-[#4CA87A]">
                        {Math.round(ds.clean_score)}%
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedDataset(ds.table_name);
                            setActiveWorkspace("data");
                          }}
                          className="rounded-[5px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 py-1 text-[11px] font-medium text-[#B5B0A6] transition-colors hover:text-[#F4F1EA]"
                        >
                          Schema
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            askQuestionInWorkspace(
                              `Summarize key trends in ${ds.table_name}`,
                              ds.table_name
                            )
                          }
                          className="rounded-[5px] bg-[#D4A359]/15 px-2.5 py-1 text-[11px] font-medium text-[#E8C991] transition-colors hover:bg-[#D4A359]/25"
                        >
                          Ask
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="space-y-7 lg:col-span-5">
          <div>
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <AlertTriangle
                  className="h-4 w-4 text-[#D49A45]"
                  strokeWidth={1.5}
                />
                <h2 className="font-display text-[17px] font-semibold text-[#F4F1EA]">
                  Needs attention
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setActiveWorkspace("monitoring")}
                className="text-[12px] font-medium text-[#D4A359] hover:underline"
              >
                Monitoring
              </button>
            </div>

            {loadingFeed ? (
              <LoadingSkeleton rows={2} />
            ) : investigations.length === 0 ? (
              <div className="border-y border-[#F4F1EA]/[0.08] py-3 text-[12px] text-[#7C7870]">
                {monitors.length > 0
                  ? `${monitors.length} KPI monitor${
                      monitors.length === 1 ? "" : "s"
                    } active. No breaches detected.`
                  : "No KPI breaches or anomaly investigations triggered."}
              </div>
            ) : (
              <div className="divide-y divide-[#F4F1EA]/[0.07] border-y border-[#F4F1EA]/[0.08]">
                {investigations.slice(0, 3).map((inv) => (
                  <div key={inv.investigation_id} className="py-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[12px] font-medium text-[#F4F1EA]">
                        {inv.table_name}.{inv.metric}
                      </span>
                      <StatusBadge tone="warning">{inv.severity}</StatusBadge>
                    </div>
                    <p className="mt-1 line-clamp-2 text-[12px] text-[#B5B0A6]">
                      {inv.executive_summary || inv.trigger_reason}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div>
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-display text-[17px] font-semibold text-[#F4F1EA]">
                Discovered insights
              </h2>
              <button
                type="button"
                onClick={() => setActiveWorkspace("ask")}
                className="text-[12px] font-medium text-[#D4A359] hover:underline"
              >
                History
              </button>
            </div>

            {loadingFeed ? (
              <LoadingSkeleton rows={3} />
            ) : recentInsights.length === 0 ? (
              <div className="border-y border-[#F4F1EA]/[0.08] py-3 text-[12px] text-[#7C7870]">
                No completed analyses yet.
              </div>
            ) : (
              <div className="divide-y divide-[#F4F1EA]/[0.07] border-y border-[#F4F1EA]/[0.08]">
                {recentInsights.map(({ question, insight, item }) => (
                  <button
                    key={item.analysis_id}
                    type="button"
                    onClick={() => openRestoredAnalysis(item)}
                    className="block w-full py-3 text-left transition-colors hover:bg-[#14161A]/60"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-[13px] font-medium text-[#F4F1EA]">
                        {question}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] text-[#7C7870]">
                        {item.table_name || "query"}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-[12px] text-[#B5B0A6]">
                      {insight}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </motion.section>

      {/* Band 4: Platform Activity Timeline */}
      <motion.section
        variants={staggerItemVariants}
        className="border-t border-[#F4F1EA]/[0.08] pt-6"
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
            Recent platform activity
          </h2>
          <StatusBadge
            tone={wsStatus === "connected" ? "info" : "neutral"}
            dot
          >
            {wsStatus === "connected" ? "Live stream" : wsStatus}
          </StatusBadge>
        </div>

        {loadingFeed ? (
          <LoadingSkeleton rows={2} />
        ) : mergedEvents.length === 0 ? (
          <p className="text-[12px] text-[#7C7870]">
            No platform events recorded yet.
          </p>
        ) : (
          <div className="divide-y divide-[#F4F1EA]/[0.06] border-y border-[#F4F1EA]/[0.08]">
            {mergedEvents.map((ev) => (
              <div
                key={ev.event_id}
                className="flex flex-wrap items-center justify-between gap-3 py-2.5 text-[12px]"
              >
                <div className="flex min-w-0 flex-1 items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      ev.severity === "high" || ev.severity === "critical"
                        ? "bg-[#D96B6B]"
                        : ev.severity === "warning"
                        ? "bg-[#D49A45]"
                        : "bg-[#D4A359]"
                    }`}
                  />
                  <span className="font-medium text-[#F4F1EA]">{ev.title}</span>
                  <span className="truncate text-[#B5B0A6]">{ev.message}</span>
                </div>
                <span className="shrink-0 font-mono text-[11px] text-[#7C7870]">
                  {new Date(ev.created_at).toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </span>
              </div>
            ))}
          </div>
        )}
      </motion.section>
    </motion.div>
  );
}
