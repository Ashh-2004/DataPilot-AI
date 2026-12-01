import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  BarChart2,
  Code2,
  Database,
  Filter,
  History,
  Play,
  X,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import { springNav, transitionFast, transitionStandard } from "../lib/motion";
import type {
  AnalysisHistoryItem,
  DatasetReport,
  DrilldownResponse,
  SQLResponse,
} from "../types/api";
import { SmartChart } from "../components/charts/SmartChart";
import { DataTable } from "../components/data/DataTable";
import {
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

type AnalysisMode = "drilldown" | "sql";
type ChartTypeChoice = "auto" | "bar" | "line" | "area" | "pie" | "scatter";

export function AnalysisPage() {
  const {
    datasets,
    selectedDataset,
    setSelectedDataset,
    setActiveWorkspace,
    pendingAnalysisContext,
    clearPendingAnalysisContext,
  } = useApp();

  const [mode, setMode] = useState<AnalysisMode>("drilldown");
  const [report, setReport] = useState<DatasetReport | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>([]);

  const [groupBy, setGroupBy] = useState<string>("");
  const [metricCol, setMetricCol] = useState<string>("");
  const [filters, setFilters] = useState<Record<string, unknown>>({});
  const [chartType, setChartType] = useState<ChartTypeChoice>("auto");
  const [drilldown, setDrilldown] = useState<DrilldownResponse | null>(null);
  const [drillLoading, setDrillLoading] = useState(false);
  const [drillError, setDrillError] = useState<string | null>(null);

  const [sqlText, setSqlText] = useState("");
  const [sqlResult, setSqlResult] = useState<SQLResponse | null>(null);
  const [sqlLoading, setSqlLoading] = useState(false);
  const [sqlError, setSqlError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listHistory({ limit: 15 })
      .then(setHistory)
      .catch(() => setHistory([]));
  }, []);

  useEffect(() => {
    if (!selectedDataset) {
      setReport(null);
      return;
    }
    let cancelled = false;
    api
      .getDatasetReport(selectedDataset)
      .then((rep) => {
        if (cancelled) return;
        setReport(rep);
        const cols = rep.profile?.columns || [];
        const isNumType = (t: string) => /int|double|float|decimal|numeric|real|bigint/i.test(t);
        const isDateType = (t: string) => /date|time|timestamp/i.test(t);
        const dims = cols.filter(
          (c) =>
            c.logical_type === "categorical" ||
            c.logical_type === "datetime" ||
            isDateType(c.type || "") ||
            /varchar|text|string|object/i.test(c.type || c.dtype || "")
        );
        const nums = cols.filter(
          (c) =>
            c.logical_type === "numeric" ||
            isNumType(c.type || c.dtype || "")
        );
        setGroupBy((prev) =>
          prev && cols.some((c) => c.name === prev)
            ? prev
            : dims[0]?.name || cols[0]?.name || ""
        );
        setMetricCol((prev) =>
          prev && cols.some((c) => c.name === prev)
            ? prev
            : nums[0]?.name || ""
        );
        setFilters({});
        setSqlText(`SELECT *\nFROM "${selectedDataset}"\nLIMIT 50;`);
      })
      .catch(() => {
        if (!cancelled) setReport(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDataset]);

  useEffect(() => {
    if (pendingAnalysisContext) {
      if (pendingAnalysisContext.metric) {
        setMetricCol(pendingAnalysisContext.metric);
      }
      clearPendingAnalysisContext();
    }
  }, [pendingAnalysisContext, clearPendingAnalysisContext]);

  const runDrilldown = useCallback(
    async (nextFilters = filters) => {
      if (!selectedDataset) return;
      setDrillLoading(true);
      setDrillError(null);
      try {
        const res = await api.drilldown({
          table_name: selectedDataset,
          filters: nextFilters,
          group_by: groupBy || null,
          metric_col: metricCol || null,
          limit: 200,
        });
        setDrilldown(res);
      } catch (err) {
        setDrillError(
          err instanceof ApiError ? err.detail : "Drilldown query failed."
        );
      } finally {
        setDrillLoading(false);
      }
    },
    [selectedDataset, filters, groupBy, metricCol]
  );

  useEffect(() => {
    if (selectedDataset && mode === "drilldown") {
      runDrilldown(filters);
    }
  }, [selectedDataset, groupBy, metricCol, mode, filters, runDrilldown]);

  const runSqlQuery = async () => {
    if (!sqlText.trim()) return;
    setSqlLoading(true);
    setSqlError(null);
    try {
      const res = await api.runSql(sqlText);
      setSqlResult(res);
    } catch (err) {
      setSqlError(
        err instanceof ApiError ? err.detail : "SQL execution failed."
      );
    } finally {
      setSqlLoading(false);
    }
  };

  const columns = useMemo(() => report?.profile?.columns || [], [report]);

  const customChartSpec = useMemo(() => {
    if (!drilldown?.chart && chartType === "auto") return null;
    return {
      ...(drilldown?.chart || {}),
      chart_type:
        chartType === "auto"
          ? drilldown?.chart?.chart_type || drilldown?.chart?.type
          : chartType,
    };
  }, [drilldown, chartType]);

  if (datasets.length === 0) {
    return (
      <div className="space-y-5">
        <PageHeader
          title="Analysis"
          subtitle="Interactive visual exploration, hierarchical drilldowns, and read-only SQL workbench"
        />
        <EmptyState
          icon={<Database className="h-5 w-5" strokeWidth={1.5} />}
          title="No datasets available"
          description="Upload a dataset in the Data Workspace to start exploring charts, drilldowns, and SQL queries."
          action={
            <button
              type="button"
              onClick={() => setActiveWorkspace("data")}
              className="rounded-[7px] bg-[#D4A359] px-4 py-2 text-[13px] font-semibold text-[#0D0E11] hover:bg-[#D4A359]/90"
            >
              Go to Data Workspace
            </button>
          }
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Analysis"
        subtitle="Explore multi-dimensional slices, configure charts from live DuckDB results, and inspect read-only SQL"
        actions={
          <div className="inline-flex rounded-[8px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-1">
            {(
              [
                { id: "drilldown", label: "Visual canvas", icon: BarChart2 },
                { id: "sql", label: "SQL workbench", icon: Code2 },
              ] as const
            ).map((item) => {
              const Icon = item.icon;
              const active = mode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setMode(item.id)}
                  className={`relative inline-flex items-center gap-1.5 rounded-[6px] px-3 py-1.5 text-[12px] font-medium transition-colors ${
                    active ? "text-[#F4F1EA]" : "text-[#7C7870] hover:text-[#F4F1EA]"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="analysis-mode-pill"
                      transition={springNav}
                      className="absolute inset-0 rounded-[6px] bg-[#1C1F25]"
                    />
                  )}
                  <Icon
                    className={`relative z-10 h-3.5 w-3.5 ${active ? "text-[#D4A359]" : ""}`}
                    strokeWidth={1.5}
                  />
                  <span className="relative z-10">{item.label}</span>
                </button>
              );
            })}
          </div>
        }
      />

      <AnimatePresence mode="wait">
        {mode === "drilldown" ? (
          <motion.div
            key="drilldown"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={transitionFast}
            className="grid grid-cols-1 gap-5 lg:grid-cols-12"
          >
            <aside className="space-y-4 lg:col-span-3">
              <div className="dp-panel space-y-3.5 rounded-[10px] p-4">
                <div className="text-[12px] font-semibold text-[#F4F1EA]">
                  Chart configuration
                </div>

                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Dimension (Group by)
                  </label>
                  <select
                    value={groupBy}
                    onChange={(e) => setGroupBy(e.target.value)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="">None (Raw rows)</option>
                    {columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Metric column
                  </label>
                  <select
                    value={metricCol}
                    onChange={(e) => setMetricCol(e.target.value)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="">Row count</option>
                    {columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Visualization type
                  </label>
                  <select
                    value={chartType}
                    onChange={(e) =>
                      setChartType(e.target.value as ChartTypeChoice)
                    }
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="auto">Auto (Recommended)</option>
                    <option value="bar">Bar chart</option>
                    <option value="line">Line chart</option>
                    <option value="area">Area chart</option>
                    <option value="pie">Donut / Pie</option>
                    <option value="scatter">Scatter plot</option>
                  </select>
                </div>

                {Object.keys(filters).length > 0 && (
                  <div className="border-t border-[#F4F1EA]/[0.08] pt-3">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] text-[#B5B0A6]">
                      <span className="inline-flex items-center gap-1">
                        <Filter className="h-3 w-3 text-[#D4A359]" strokeWidth={1.5} />
                        Active filters
                      </span>
                      <button
                        type="button"
                        onClick={() => setFilters({})}
                        className="text-[#D4A359] hover:underline"
                      >
                        Clear all
                      </button>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {Object.entries(filters).map(([k, v]) => (
                        <span
                          key={k}
                          className="inline-flex items-center gap-1 rounded-[6px] border border-[#D4A359]/30 bg-[#D4A359]/12 px-2 py-0.5 font-mono text-[11px] text-[#E8C991]"
                        >
                          {k}={String(v)}
                          <button
                            type="button"
                            onClick={() => {
                              const copy = { ...filters };
                              delete copy[k];
                              setFilters(copy);
                            }}
                          >
                            <X className="h-3 w-3" strokeWidth={1.5} />
                          </button>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="dp-panel rounded-[10px] p-4">
                <div className="mb-2.5 flex items-center gap-1.5 text-[12px] font-semibold text-[#F4F1EA]">
                  <History className="h-3.5 w-3.5 text-[#7C7870]" strokeWidth={1.5} />
                  Load past query
                </div>
                {history.length === 0 ? (
                  <p className="text-[12px] text-[#7C7870]">
                    No saved history yet
                  </p>
                ) : (
                  <div className="max-h-60 space-y-1.5 overflow-y-auto">
                    {history.slice(0, 8).map((h) => (
                      <button
                        key={h.analysis_id}
                        type="button"
                        onClick={() => {
                          if (h.table_name) {
                            setSelectedDataset(h.table_name.split(",")[0]);
                          }
                          if (h.generated_sql) {
                            setSqlText(h.generated_sql);
                            setMode("sql");
                          }
                        }}
                        className="block w-full rounded-[6px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] p-2 text-left text-[11px] text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/18 hover:text-[#F4F1EA]"
                      >
                        <div className="line-clamp-2 font-medium text-[#F4F1EA]">
                          {h.question}
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </aside>

            <div className="space-y-4 lg:col-span-9">
              {drillError && (
                <ErrorBanner
                  message={drillError}
                  onRetry={() => runDrilldown(filters)}
                />
              )}

              {drillLoading ? (
                <div className="dp-panel rounded-[10px] p-6">
                  <LoadingSkeleton rows={6} />
                </div>
              ) : drilldown ? (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={transitionStandard}
                  className="space-y-4"
                >
                  {drilldown.kpi_cards && drilldown.kpi_cards.length > 0 && (
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      {drilldown.kpi_cards.slice(0, 4).map((kpi, i) => (
                        <div key={i} className="dp-panel rounded-[10px] p-3.5">
                          <div className="text-[11px] text-[#7C7870]">
                            {kpi.label || kpi.title || kpi.name}
                          </div>
                          <div className="mt-1 tabular-nums font-mono text-[18px] font-semibold text-[#F4F1EA]">
                            {typeof kpi.value === "number"
                              ? kpi.value.toLocaleString(undefined, {
                                  maximumFractionDigits: 2,
                                })
                              : String(kpi.value)}
                            {kpi.unit ? ` ${kpi.unit}` : ""}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  <SmartChart
                    spec={customChartSpec}
                    rows={drilldown.results}
                    columns={drilldown.columns}
                    height={340}
                    onMarkClick={(xVal) => {
                      if (groupBy && xVal != null) {
                        setFilters((prev) => ({ ...prev, [groupBy]: xVal }));
                      }
                    }}
                  />

                  <DataTable
                    rows={drilldown.results}
                    columns={drilldown.columns}
                    pageSize={10}
                    exportFilename={`datapilot-analysis-${selectedDataset}.csv`}
                  />
                </motion.div>
              ) : null}
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="sql"
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={transitionFast}
            className="space-y-4"
          >
            <div className="dp-panel rounded-[10px] p-4">
              <div className="mb-2.5 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-[12px] font-semibold text-[#F4F1EA]">
                    DuckDB read-only SQL editor
                  </span>
                  <StatusBadge tone="neutral">SELECT / WITH only</StatusBadge>
                </div>
                <button
                  type="button"
                  onClick={runSqlQuery}
                  disabled={sqlLoading || !sqlText.trim()}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[6px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45"
                >
                  <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
                  {sqlLoading ? "Executing" : "Run query"}
                </button>
              </div>
              <textarea
                rows={6}
                value={sqlText}
                onChange={(e) => setSqlText(e.target.value)}
                placeholder={`SELECT * FROM "${selectedDataset}" LIMIT 50;`}
                className="w-full rounded-[8px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-3 font-mono text-[12px] leading-relaxed text-[#E8C991] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
              />
            </div>

            {sqlError && <ErrorBanner message={sqlError} />}

            {sqlResult && (
              <motion.div
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={transitionStandard}
                className="space-y-4"
              >
                <div className="flex items-center gap-3 text-[12px] text-[#B5B0A6]">
                  <StatusBadge tone="success">
                    {sqlResult.row_count.toLocaleString()} rows
                  </StatusBadge>
                  <span className="font-mono">
                    {sqlResult.elapsed_ms.toFixed(1)} ms
                  </span>
                </div>

                {sqlResult.results.length > 0 && (
                  <SmartChart
                    rows={sqlResult.results}
                    columns={sqlResult.columns}
                    height={300}
                  />
                )}

                <DataTable
                  rows={sqlResult.results}
                  columns={sqlResult.columns}
                  pageSize={12}
                  exportFilename="datapilot-sql-result.csv"
                />
              </motion.div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
